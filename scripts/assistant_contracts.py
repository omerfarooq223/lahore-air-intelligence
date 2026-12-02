"""Advisory assistant contracts, schema validation, and forecast lookup verification."""
import csv
import hashlib
import math
import re
from pathlib import Path
from data_pipeline import ROOT

PREDICTION_COLUMNS = ['sensor_id','target_date','predicted_pm25','hazardous']


class ForecastLookup:
    def __init__(self, predictions_path=None):
        with (ROOT/'holdout/holdout_inputs.csv').open(newline='') as f:
            holdout = list(csv.DictReader(f))
        self.pairs = {(r['sensor_id'], r['target_date']) for r in holdout}
        self.areas = {r['area'].casefold(): (r['sensor_id'],r['area']) for r in holdout}
        self.values = {}
        if predictions_path is not None:
            with Path(predictions_path).open(newline='') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != PREDICTION_COLUMNS:
                    raise ValueError('Incorrect predictions columns/order')
                self.validate_rows(list(reader))

    def validate_rows(self, rows):
        values = {}
        if len(rows) != 150:
            raise ValueError('Exactly 150 prediction rows required')
        for row in rows:
            if set(row) != set(PREDICTION_COLUMNS) or any(v is None or str(v).strip()=='' for v in row.values()):
                raise ValueError('Missing/extra columns or empty cells')
            key = row['sensor_id'], row['target_date']
            if key not in self.pairs or key in values:
                raise ValueError('Unknown or duplicate prediction pair')
            value = float(row['predicted_pm25'])
            if not math.isfinite(value) or value < 0 or value == -999:
                raise ValueError('Invalid concentration')
            if str(row['hazardous']) not in ('0','1') or int(row['hazardous']) != int(value >= 165):
                raise ValueError('Hazard must equal predicted PM2.5 >=165')
            values[key] = value
        if set(values) != self.pairs:
            raise ValueError('Prediction coverage mismatch')
        self.values = values

    def forecast(self, location, target_date):
        result = {'location':location,'target_date':target_date,'pm25':None,
                  'hazardous':None,'status':'unavailable','source':'team_model'}
        if not isinstance(location,str) or not isinstance(target_date,str):
            return result
        area = self.areas.get(location.strip().casefold())
        if area is None or (area[0],target_date) not in self.values:
            return result
        value = self.values[area[0],target_date]
        return {**result,'location':area[1],'pm25':value,'hazardous':bool(value>=165),'status':'ok'}


def tokens(text):
    replacements = {'school':'school schools','mask':'mask masks','smog':'smog pm2.5',
                    'bachon':'children','bachay':'children','saans':'breathing respiratory',
                    'band':'close closure','gaari':'vehicle','buzurg':'elderly'}
    words = re.findall(r'[\w.]+',text.casefold())
    return set(' '.join(replacements.get(w,w) for w in words).split())


class DocumentIndex:
    def __init__(self):
        self.documents = []
        for path in sorted((ROOT/'docs').glob('*.md')):
            # Strip comments before any passage can be used as evidence.
            raw = path.read_text()
            text = re.sub(r'<!--.*?-->','',raw,flags=re.S)
            match = re.search(r'^---\s*\n(.*?)\n---\s*$',text,re.M|re.S)
            if not match:
                raise ValueError(f'Missing metadata in {path.name}')
            metadata = dict(line.split(':',1) for line in match.group(1).splitlines() if ':' in line)
            metadata = {k.strip():v.strip() for k,v in metadata.items()}
            if metadata['status'] == 'superseded':
                continue
            body=text[match.end():].strip()
            self.documents.append({'id':metadata['document_id'],'metadata':metadata,
                                   'body':body,'passages':[p.strip() for p in body.split('\n\n') if p.strip()]})

    def retrieve(self, question, limit=3):
        query=tokens(question)
        scored=[]
        for document in self.documents:
            for number,passage in enumerate(document['passages']):
                score=len(query & tokens(passage+' '+document['metadata']['title']))
                if score:
                    scored.append((score,document['id'],number,passage,document['metadata']))
        scored.sort(key=lambda x:(-x[0],x[1],x[2]))
        return [{'document_id':did,'passage_number':number,'text':passage,'metadata':md,'score':score}
                for score,did,number,passage,md in scored[:limit]]


def ask_response(question, answer, retrieved, used_ids, forecast_executed=False):
    """Contract helper, not full intent-routing/generation. Caller owns grounding."""
    available={p['document_id'] for p in retrieved}
    if not set(used_ids)<=available:
        raise ValueError('Citation was not retrieved')
    if not isinstance(answer,str) or type(forecast_executed) is not bool:
        raise ValueError('Invalid response types')
    return {'question_id':hashlib.sha256(question.encode()).hexdigest()[:12],
            'answer':answer,'sources':list(dict.fromkeys(used_ids)),
            'forecast_called':forecast_executed}
