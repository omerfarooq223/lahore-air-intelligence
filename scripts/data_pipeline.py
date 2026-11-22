"""Metadata-selected daily sensor data processing with legacy EPA AQI inversion."""
import csv
import math
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from aqi_to_pm25_legacy import aqi_to_pm25 as legacy_aqi_to_pm25

ROOT = Path(__file__).resolve().parents[1]
PKT = timezone(timedelta(hours=5))


def aqi_to_pm25(value, converter=None):
    """Configure only an authoritative conversion callable; do not guess breakpoints."""
    if converter is None:
        raise ValueError('AQI conversion unavailable: configure approved standard/version first')
    result = float(converter(value))
    if not math.isfinite(result) or result < 0:
        raise ValueError('Conversion returned invalid concentration')
    return result


def read_daily(converter=legacy_aqi_to_pm25):
    with (ROOT/'weather/sensor_metadata.csv').open(newline='') as f:
        metadata = list(csv.DictReader(f))
    assert len({m['sensor_id'] for m in metadata}) == len(metadata) == 15
    md = {m['sensor_id']: m for m in metadata}
    out = []
    for batch in ('batch_1', 'batch_2'):
        with (ROOT/f'sensors/{batch}_sensor_data.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                m = md[r['sensor_id']]
                if m['batch'] != batch:
                    continue
                dt = datetime.fromisoformat(r['timestamp'])
                if m['timezone'] == 'UTC':
                    dt = dt.replace(tzinfo=timezone.utc).astimezone(PKT)
                elif m['timezone'] == 'PKT':
                    dt = dt.replace(tzinfo=PKT)
                else:
                    raise ValueError(f"Unsupported timezone: {m['timezone']}")
                raw = float(r['reading_value'])
                flags, pm25 = [], None
                assert math.isfinite(raw)
                if raw == -999:
                    flags.append('sentinel')
                elif m['unit_type'] == 'PM2.5':
                    assert raw >= 0
                    pm25 = raw
                elif m['unit_type'] == 'AQI':
                    if converter is None:
                        flags.append('aqi_conversion_unavailable')
                    else:
                        pm25 = aqi_to_pm25(raw, converter)
                else:
                    raise ValueError(f"Unsupported unit: {m['unit_type']}")
                out.append({'sensor_id': r['sensor_id'], 'area': m['area'], 'batch': batch,
                            'date': dt.date(), 'raw_timestamp': r['timestamp'],
                            'raw_value': raw, 'unit': m['unit_type'], 'pm25': pm25,
                            'quality_flags': flags, 'source_file': f'sensors/{batch}_sensor_data.csv',
                            'source_timezone':m['timezone'],'output_unit':'ug/m3',
                            'conversion_id':('identity_pm25' if m['unit_type']=='PM2.5' else
                                             'epa_2012_inverse' if converter is legacy_aqi_to_pm25 else
                                             'unconfigured' if converter is None else 'custom_explicit'),
                            'conversion_metadata':({'standard':'US EPA legacy 2012 PM2.5 subindex',
                               'method':'piecewise inverse interpolation; no output rounding',
                               'input_quantization':'integer AQI; approximate original concentration',
                               'reference':'https://www.airnow.gov/sites/default/files/2020-05/aqi-technical-assistance-document-sept2018.pdf'}
                              if m['unit_type']=='AQI' and converter is legacy_aqi_to_pm25 else {})})
    assert len(out) == len({(r['sensor_id'], r['date']) for r in out}) == 1800
    return sorted(out, key=lambda r: (r['sensor_id'], r['date']))


def clean_at_cutoff(rows, cutoff):
    """All inspection uses <=cutoff. PM2.5 flat-lines detected once 3 days exist.
    AQI repeats remain suspects because quantization can explain them.
    """
    selected = [dict(r, quality_flags=list(r['quality_flags'])) for r in rows if r['date'] <= cutoff]
    groups = defaultdict(list)
    for r in selected:
        groups[r['sensor_id']].append(r)
    for rs in groups.values():
        run = []
        for r in sorted(rs, key=lambda x:x['date']):
            if run and (r['date']-run[-1]['date'] != timedelta(days=1) or r['raw_value'] != run[-1]['raw_value']):
                run = []
            run.append(r)
            if len(run) >= 3 and r['raw_value'] != -999:
                for old in run:
                    flag = 'stuck_pm25' if old['unit'] == 'PM2.5' else 'repeat_aqi_suspect'
                    if flag not in old['quality_flags']:
                        old['quality_flags'].append(flag)
                    if old['unit'] == 'PM2.5':
                        old['pm25'] = None
    return selected


def recent_average(rows, sensor_id, cutoff):
    history = [r for r in clean_at_cutoff(rows, cutoff) if r['sensor_id'] == sensor_id and r['pm25'] is not None]
    if not history:
        return None
    history.sort(key=lambda r:r['date'])
    return sum(r['pm25'] for r in history[-7:])/len(history[-7:])
