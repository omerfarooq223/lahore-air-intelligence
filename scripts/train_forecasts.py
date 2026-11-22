#!/usr/bin/env python3
"""Small chronological experiment, selected-model refit, provisional 150-row candidate."""
import os
# Deterministic, bounded thread use before numerical-library import.
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
import csv
import hashlib
import json
import platform
from datetime import date
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from forecast_features import ROOT, FeatureBuilder, load_sources, load_weather
from validate_baseline import metrics
from assistant_contracts import ForecastLookup

DEV=[date(2026,9,8),date(2026,9,18),date(2026,9,28),date(2026,10,8)]
FINAL=date(2026,10,18)
CANDIDATES=['recent_average','ridge_10','ridge_100','hgb_7','hgb_15']


def model(name):
    if name.startswith('ridge_'):
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge(alpha=float(name.split('_')[1])))
    leaves=int(name.split('_')[1])
    return HistGradientBoostingRegressor(max_leaf_nodes=leaves,min_samples_leaf=40,
                max_iter=150,learning_rate=.05,l2_regularization=10.,
                early_stopping=False,random_state=42)


def summary(records):
    return {'aggregate':metrics([(r['actual'],r['predicted']) for r in records]),
            'per_horizon':{str(h):metrics([(r['actual'],r['predicted']) for r in records if r['horizon']==h]) for h in range(1,11)},
            'per_sensor':{sid:metrics([(r['actual'],r['predicted']) for r in records if r['sensor_id']==sid]) for sid in sorted({r['sensor_id'] for r in records})}}


def evaluate(builder,cutoff,names):
    X,y,training_keys=builder.training(cutoff)
    Xt,yt,keys=builder.evaluation(cutoff)
    assert len(X)>0 and len(Xt)>0 and np.isfinite(y).all()
    boundary={'cutoff':str(cutoff),'training_rows':len(y),
              'latest_training_target':max(k[2] for k in training_keys),
              'latest_training_origin':max(k[1] for k in training_keys),
              'latest_validation_observation':str(builder.origin_history(cutoff)[0]),
              'first_validation_target':min(k[2] for k in keys),'last_validation_target':max(k[2] for k in keys)}
    assert boundary['latest_training_target']<boundary['first_validation_target']
    result={}
    for name in names:
        if name=='recent_average':
            pred=builder.baseline(keys)
        else:
            estimator=model(name)
            estimator.fit(X,y)
            pred=np.maximum(0.,estimator.predict(Xt))
        assert np.isfinite(pred).all()
        result[name]=[{'sensor_id':k[0],'cutoff':k[1],'target_date':k[2],'horizon':k[3],
                       'actual':float(a),'predicted':float(p)} for k,a,p in zip(keys,yt,pred)]
    return result,boundary


def run_mode(mode,delay):
    rows=load_sources(mode)
    builder=FeatureBuilder(rows,load_weather(),delay)
    dev={name:[] for name in CANDIDATES}
    boundaries=[]
    fold_metrics=[]
    for cutoff in DEV:
        records,boundary=evaluate(builder,cutoff,CANDIDATES)
        boundaries.append(boundary)
        fold_metrics.append({'cutoff':str(cutoff),'candidates':{name:summary(rs)['aggregate'] for name,rs in records.items()}})
        for name,rs in records.items():
            dev[name]+=rs
    dev_summary={name:summary(rs) for name,rs in dev.items()}
    # Predeclared primary criterion: minimum development RMSE. Hazard metrics
    # are reported, never used for an arbitrary threshold/alarm override.
    selected=min(CANDIDATES,key=lambda n:(dev_summary[n]['aggregate']['rmse'],dev_summary[n]['aggregate']['mae'],n))
    final,boundary=evaluate(builder,FINAL,list(dict.fromkeys(['recent_average',selected])))
    boundaries.append(boundary)
    final_summary={name:summary(rs) for name,rs in final.items()}
    print(mode,'selected',selected,flush=True)
    for name in CANDIDATES:
        print('development',name,json.dumps(dev_summary[name]['aggregate']),flush=True)
    for name in final:
        print('reserved final',name,json.dumps(final_summary[name]['aggregate']),flush=True)
    legacy={name:summary([r for r in dev[name] if r['cutoff'] in ('2026-09-28','2026-10-08')]+final[name]) for name in final}
    missed=[r for r in dev[selected]+final[selected] if r['actual']>=165 and r['predicted']<165]
    result={'source_mode':mode,'delay_days':delay,'sensor_ids':builder.sensors,
            'selection_rule':'Lowest aggregate development RMSE, then MAE; final block is not used for selection',
            'selected_model':selected,'development':dev_summary,'development_folds':fold_metrics,
            'final':final_summary,'boundaries':boundaries,
            'legacy_three_blocks':legacy,'selected_missed_hazardous_events':missed}
    # Checkpoint contains actual backtest forecasts, not merely summary metrics.
    out=ROOT/'audit'/f'backtest_{mode}.csv'
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['split','model','sensor_id','cutoff','target_date','horizon','actual','predicted'])
        writer.writeheader()
        for name,rs in dev.items():
            writer.writerows(dict(split='development',model=name,**r) for r in rs)
        for name,rs in final.items():
            writer.writerows(dict(split='reserved_final',model=name,**r) for r in rs)
    return result


def write_candidate(results,delay):
    # Authoritative coverage remains 8 sensors. Complete candidate explicitly
    # uses one consistent Batch-1 provisional model for all 15, no mixed units.
    manifest_path = ROOT/'prediction_manifest.json' if (ROOT/'prediction_manifest.json').is_file() else ROOT/'audit/prediction_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get('source_mode')=='metadata_authoritative':
        raise RuntimeError('Refusing to overwrite metadata candidate with legacy fallback; use the frozen checkpoint for historical reproduction')
    chosen=results['batch1_provisional']['selected_model']
    builder=FeatureBuilder(load_sources('batch1_provisional'),load_weather(True),delay)
    cutoff=date(2026,10,28)
    with (ROOT/'holdout/holdout_inputs.csv').open(newline='') as f:
        inputs=list(csv.DictReader(f))
    X=[]; keys=[]
    for r in inputs:
        target=date.fromisoformat(r['target_date'])
        horizon=(target-cutoff).days
        X.append(builder.features(r['sensor_id'],cutoff,horizon))
        keys.append((r['sensor_id'],str(cutoff),r['target_date'],horizon))
    if chosen=='recent_average':
        pred=builder.baseline(keys)
    else:
        Xtrain,ytrain,trainkeys=builder.training(cutoff)
        estimator=model(chosen)
        estimator.fit(Xtrain,ytrain)
        pred=np.maximum(0.,estimator.predict(np.asarray(X,float)))
    assert len(pred)==150 and np.isfinite(pred).all()
    rows=[]
    for r,p in zip(inputs,pred):
        value=float(round(float(p),6))
        rows.append({'sensor_id':r['sensor_id'],'target_date':r['target_date'],
                     'predicted_pm25':value,'hazardous':int(value>=165)})
    ForecastLookup().validate_rows(rows)
    pred_path = ROOT/'models/predictions.csv' if (ROOT/'models').is_dir() else ROOT/'predictions.csv'
    with pred_path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['sensor_id','target_date','predicted_pm25','hazardous'])
        writer.writeheader();writer.writerows(rows)
    manifest={'status':'CANDIDATE ONLY — not event-submitted; complete coverage uses provisional Batch-1 source assumption',
              'source_mode':'batch1_provisional','selected_model':chosen,'observation_delay_days':delay,
              'sensor_cutoff':'2026-10-28','latest_actual_observation_used':str(builder.origin_history(cutoff)[0]),
              'forecast_horizons':list(range(1,11)),'aqi_conversion_used':False,
              'unconfirmed_sensor_ids':[f'S{i:02d}' for i in range(2,16,2)],
              'holdout_weather_used':True,'target_weather_validation':'historical observed weather proxy, not archived issue-time forecasts',
              'predictions_sha256':hashlib.sha256((ROOT/'predictions.csv').read_bytes()).hexdigest(),
              'hazardous_predictions':sum(r['hazardous'] for r in rows)}
    (ROOT/'audit/prediction_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def markdown(report):
    lines=['# Sprint 1 forecast evaluation','','Direct horizons 1–10. Sensor observations delayed one day; target weather permitted as an explicit oracle-weather proxy. Development cutoffs September 8, 18, 28 and October 8. Reserved final cutoff October 18. Candidate selection uses development RMSE only.','',
           '| Source mode / split | Model | N | MAE | RMSE | Recall | Precision | FP | FN |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v):
        return 'undefined' if v is None else f'{v:.3f}'
    for mode,result in report['results'].items():
        for split in ('development','final'):
            for name,s in result[split].items():
                m=s['aggregate']
                lines.append(f"| {mode} / {split} | {name} | {m['n']} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['recall'])} | {fmt(m['precision'])} | {m['fp']} | {m['fn']} |")
    for mode,result in report['results'].items():
        lines += ['',f"## {mode}: selected {result['selected_model']} — reserved final block",'',
                  '| Horizon | N | Baseline MAE | Selected MAE | Selected RMSE | TP | FP | FN |','|---:|---:|---:|---:|---:|---:|---:|---:|']
        chosen=result['final'][result['selected_model']]['per_horizon']
        baseline=result['final']['recent_average']['per_horizon']
        for h,m in chosen.items():
            lines.append(f"| {h} | {m['n']} | {fmt(baseline[h]['mae'])} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {m['tp']} | {m['fp']} | {m['fn']} |")
    lines += ['', '## Candidate provenance', '', '```json',json.dumps(report['manifest'],indent=2),'```','',
              'All-source fallback results are provisional, including their validation targets for the seven metadata-AQI sensors. They do not validate authoritative AQI conversion. No future sensor readings enter features, and no training target crosses a validation boundary. Full fold boundaries, per-sensor/horizon metrics and raw backtests are saved alongside this report.']
    (ROOT/'audit/forecast_evaluation.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--delay',type=int,choices=(0,1),default=1)
    args=parser.parse_args()
    results={mode:run_mode(mode,args.delay) for mode in ('metadata_verified','batch1_provisional')}
    report={'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,
            'seed':42,'candidates':CANDIDATES,'results':results}
    report['input_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('sensors','weather','holdout') for p in sorted((ROOT/folder).glob('*.csv'))}
    report['manifest']=write_candidate(results,args.delay)
    (ROOT/'audit/forecast_evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    markdown(report)
    print('Candidate generated and validated:',json.dumps(report['manifest']),flush=True)


if __name__=='__main__':
    main()
