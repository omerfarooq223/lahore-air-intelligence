#!/usr/bin/env python3
"""Partial-coverage baseline validation. Never writes predictions.csv."""
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from data_pipeline import ROOT, read_daily, clean_at_cutoff, recent_average


def metrics(pairs):
    if not pairs:
        return {'n': 0}
    actual, predicted = zip(*pairs)
    err = [p-a for a,p in pairs]
    tp=sum(a>=165 and p>=165 for a,p in pairs)
    fp=sum(a<165 and p>=165 for a,p in pairs)
    fn=sum(a>=165 and p<165 for a,p in pairs)
    tn=sum(a<165 and p<165 for a,p in pairs)
    return {'n':len(pairs), 'mae':sum(abs(e) for e in err)/len(err),
            'rmse':math.sqrt(sum(e*e for e in err)/len(err)), 'bias':sum(err)/len(err),
            'tp':tp,'fp':fp,'fn':fn,'tn':tn,
            'hazard_prevalence':(tp+fn)/len(pairs),
            'precision':tp/(tp+fp) if tp+fp else None,
            'recall':tp/(tp+fn) if tp+fn else None,
            'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'false_positive_rate':fp/(fp+tn) if fp+tn else None}


def evaluate(rows, delay):
    sensors=sorted({r['sensor_id'] for r in rows if r['unit']=='PM2.5'})
    all_pairs, by_sensor, by_horizon, folds = [], defaultdict(list), defaultdict(list), []
    for cutoff in (date(2026,9,28), date(2026,10,8), date(2026,10,18)):
        available=cutoff-timedelta(days=delay)
        forecasts={sid:recent_average(rows,sid,available) for sid in sensors}
        # Labels are evaluation-only, never feature inputs.
        labels=clean_at_cutoff(rows,cutoff+timedelta(days=10))
        fold_pairs=[]
        for r in labels:
            h=(r['date']-cutoff).days
            if r['sensor_id'] not in sensors or not 1<=h<=10 or r['pm25'] is None:
                continue
            p=forecasts[r['sensor_id']]
            assert p is not None and math.isfinite(p)
            pair=(r['pm25'],p)
            fold_pairs.append(pair); all_pairs.append(pair)
            by_sensor[r['sensor_id']].append(pair); by_horizon[h].append(pair)
        folds.append({'cutoff':str(cutoff),'latest_feature_date_allowed':str(available),
                      'target_start':str(cutoff+timedelta(days=1)),
                      'target_end':str(cutoff+timedelta(days=10)),**metrics(fold_pairs)})
    return {'verified_sensor_ids':sensors,'observation_delay_days':delay,'folds':folds,
            'aggregate':metrics(all_pairs), 'per_sensor':{s:metrics(v) for s,v in by_sensor.items()},
            'per_horizon':{str(h):metrics(v) for h,v in sorted(by_horizon.items())}}


def main():
    rows=read_daily()
    result={'status':'LEGACY eight raw-PM2.5 sensor benchmark; seven converted-AQI sensors intentionally excluded',
            'method':'Last seven valid concentrations known at cutoff, frozen over ten forecast days; no target weather or sensor readings used',
            'nominal':evaluate(rows,0),'one_day_delay_sensitivity':evaluate(rows,1),
            'holdout_readiness':{'experiment_sensor_count':8,'excluded_sensor_count':7,'baseline_only':True}}
    if (ROOT/'audit').is_dir():
        (ROOT/'audit/baseline_validation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('nominal','one_day_delay_sensitivity')},indent=2))
    for name in ('nominal','one_day_delay_sensitivity'):
        print(name, json.dumps(result[name]['aggregate']))
        for f in result[name]['folds']:
            print(json.dumps(f))


if __name__=='__main__':
    main()
