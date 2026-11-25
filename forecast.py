"""Frozen team forecast API. Standard library only; no training or RAG imports.

From this repository root: ``from forecast import forecast``.
Unavailable/invalid artifacts fail closed; detailed cause is ForecastService.load_error.
"""
import csv
import hashlib
import io
import json
import math
from datetime import date
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CHAMPION_SHA256='e6a8fa196da564ed758eaf0a822eb869ccca26103da5b8f8061aed43d0233731'
HOLDOUT_SHA256='458bd413ad32896d7b7301d4f110c8b287b7b7111f24272d2d2e07c01cc6b1f1'
COLUMNS=['sensor_id','target_date','predicted_pm25','hazardous']
CHAMPION_CONFIG={'base':'blend','ridge':'ridge_100','weather':False,'quantile_weight':.5}


class ForecastService:
    """Validated immutable snapshot for callers making multiple lookups.

    Custom paths must carry the same protected champion provenance. No partial
    artifact, alternative model, or reference fallback is silently served.
    """
    def __init__(self,predictions_path=None,manifest_path=None,holdout_path=None):
        self.values={};self.areas={};self.provenance=None;self.load_error=None
        predictions_path=Path(predictions_path) if predictions_path is not None else (ROOT/'models/predictions.csv' if (ROOT/'models/predictions.csv').is_file() else ROOT/'predictions.csv')
        manifest_path=Path(manifest_path) if manifest_path is not None else (ROOT/'models/prediction_manifest.json' if (ROOT/'models/prediction_manifest.json').is_file() else (ROOT/'prediction_manifest.json' if (ROOT/'prediction_manifest.json').is_file() else ROOT/'audit/prediction_manifest.json'))
        holdout_path=Path(holdout_path) if holdout_path is not None else ROOT/'holdout/holdout_inputs.csv'
        try:
            holdout_payload=holdout_path.read_bytes()
            if hashlib.sha256(holdout_payload).hexdigest()!=HOLDOUT_SHA256:
                raise ValueError('Supported area/date contract checksum mismatch')
            inputs=list(csv.DictReader(io.StringIO(holdout_payload.decode('utf-8'))))
            pairs={(r['sensor_id'],r['target_date']) for r in inputs}
            areas={};sensor_areas={}
            for r in inputs:
                sensor,area=r['sensor_id'],r['area']
                if not sensor or not area or date.fromisoformat(r['target_date']).isoformat()!=r['target_date']:
                    raise ValueError('Invalid holdout identity/date')
                if area.casefold() in areas and areas[area.casefold()]!=(sensor,area):
                    raise ValueError('Ambiguous supported area')
                if sensor in sensor_areas and sensor_areas[sensor]!=area:
                    raise ValueError('Ambiguous sensor area')
                areas[area.casefold()]=(sensor,area);sensor_areas[sensor]=area
            dates={r['target_date'] for r in inputs}
            if len(inputs)!=150 or len(pairs)!=150 or len(areas)!=15 or len(dates)!=10:
                raise ValueError('Holdout contract must be 15 areas by 10 dates')
            if pairs!={(sid,day) for sid in sensor_areas for day in dates}:
                raise ValueError('Incomplete holdout grid')
            if dates!={date.fromordinal(date(2026,10,29).toordinal()+i).isoformat() for i in range(10)}:
                raise ValueError('Unsupported holdout dates')
            # Parse and validate every row before admitting any forecast values.
            payload=predictions_path.read_bytes()
            reader=csv.DictReader(io.StringIO(payload.decode('utf-8')))
            if reader.fieldnames!=COLUMNS:raise ValueError('Incorrect CSV columns/order')
            rows=list(reader);values={}
            if len(rows)!=150:raise ValueError('Exactly 150 prediction rows required')
            for r in rows:
                if set(r)!=set(COLUMNS) or any(v is None or not str(v).strip() for v in r.values()):
                    raise ValueError('Missing/extra CSV cells')
                key=(r['sensor_id'],r['target_date'])
                if key not in pairs or key in values:raise ValueError('Unknown/duplicate prediction pair')
                value=float(r['predicted_pm25'])
                if not math.isfinite(value) or value<0:raise ValueError('Invalid PM2.5')
                if r['hazardous'] not in ('0','1') or int(r['hazardous'])!=int(value>=165):
                    raise ValueError('Hazard flag must equal PM2.5 >=165')
                values[key]=value
            if set(values)!=pairs:raise ValueError('Prediction coverage mismatch')
            manifest=json.loads(manifest_path.read_text())
            if not isinstance(manifest,dict):raise ValueError('Invalid provenance manifest')
            digest=hashlib.sha256(payload).hexdigest()
            expected={'model_config':CHAMPION_CONFIG,'source_mode':'metadata_authoritative',
                      'conversion':'epa_2012_inverse','source_counts':{'batch_1_sensors':8,'batch_2_sensors':7},
                      'opposite_batch_recovery':False,'cutoff':'2026-10-28',
                      'latest_actual_observation_used':'2026-10-27','delay_days':1,
                      'holdout_weather_used':False,'rows':150,'hazardous_predictions':0}
            if digest!=CHAMPION_SHA256 or manifest.get('sha256')!=digest:
                raise ValueError('Protected champion checksum mismatch')
            if any(manifest.get(k)!=v for k,v in expected.items()):
                raise ValueError('Protected champion provenance mismatch')
            self.areas=areas;self.values=values;self.provenance=manifest
        except (OSError,ValueError,KeyError,TypeError,csv.Error) as exc:
            self.load_error=str(exc)

    def forecast(self,location,target_date):
        # Non-string invalid arguments retain the exact response field types.
        result={'location':location if isinstance(location,str) else '',
                'target_date':target_date if isinstance(target_date,str) else '',
                'pm25':None,'hazardous':None,'status':'unavailable','source':'team_model'}
        if not isinstance(location,str) or not isinstance(target_date,str):return result
        try:
            if date.fromisoformat(target_date).isoformat()!=target_date:return result
        except ValueError:return result
        area=self.areas.get(location.strip().casefold())
        if area is None or (area[0],target_date) not in self.values:return result
        value=self.values[area[0],target_date]
        return dict(result,location=area[1],pm25=value,hazardous=bool(value>=165),status='ok')


def forecast(location,target_date):
    """Return exactly SPEC §5 from the protected CSV, independent of working directory.

    Read current files on each call so missing/modified artifacts cannot be served
    through a stale global cache. ForecastService provides an explicit validated
    snapshot when required. All values are team-model PM2.5 in µg/m³.
    """
    return ForecastService().forecast(location,target_date)
