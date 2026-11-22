#!/usr/bin/env python3
"""Metadata-compliant modeling; development selection, fixed-label sensitivity.
All artifacts stage under audit/metadata_v2; root candidate untouched until checks pass.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse
import csv
import hashlib
import json
import platform
import shutil
from datetime import date
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from forecast_features import ROOT,FeatureBuilder,load_sources,load_weather
from audit_conversion import opposite_sources
from train_forecasts import DEV,FINAL,summary
from assistant_contracts import ForecastLookup

OUT=ROOT/'audit/metadata_v2'
RIDGES=['ridge_10','ridge_100','ridge_500','ridge_1000']
BASE=RIDGES+['quantile_06','hgb_15']
WEIGHTS=(.25,.5,.75)


def estimator(name):
    if name.startswith('ridge_'):
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge(alpha=float(name.split('_')[1])))
    if name=='hgb_15':
        return HistGradientBoostingRegressor(max_leaf_nodes=15,min_samples_leaf=40,max_iter=150,
                    learning_rate=.05,l2_regularization=10,early_stopping=False,random_state=42)
    if name=='quantile_06':
        return lgb.LGBMRegressor(objective='quantile',alpha=.6,num_leaves=7,max_depth=3,
                    min_child_samples=60,n_estimators=150,learning_rate=.04,reg_lambda=10.,
                    random_state=42,deterministic=True,force_col_wise=True,n_jobs=1,verbosity=-1)
    raise ValueError(name)


def columns(builder,weather):
    weather_names={'temp','humidity','wind','humidity_squared','inverse_wind','temp_humidity'}
    return [i for i,name in enumerate(builder.names) if weather or name not in weather_names]


def fit_predict(name,X,y,Xt):
    fitted=estimator(name)
    fitted.fit(X,y)
    pred=np.maximum(0.,fitted.predict(Xt))
    assert np.isfinite(pred).all()
    return pred,fitted


def records(keys,y,pred):
    return [{'sensor_id':k[0],'cutoff':k[1],'target_date':k[2],'horizon':k[3],
             'actual':float(a),'predicted':float(p)} for k,a,p in zip(keys,y,pred)]


def combine(left,right,weight):
    assert [(r['sensor_id'],r['target_date'],r['actual']) for r in left]==[(r['sensor_id'],r['target_date'],r['actual']) for r in right]
    return [dict(a,predicted=(1-weight)*a['predicted']+weight*b['predicted']) for a,b in zip(left,right)]


def with_stability(rs):
    result=summary(rs)
    scores={cutoff:summary([r for r in rs if r['cutoff']==cutoff])['aggregate'] for cutoff in sorted({r['cutoff'] for r in rs})}
    result['cutoffs']=scores
    rmses=[v['rmse'] for v in scores.values()]
    result['stability']={'fold_rmse_min':min(rmses),'fold_rmse_max':max(rmses),'fold_rmse_std':float(np.std(rmses)),
                          'mean_fold_rmse':float(np.mean(rmses))}
    return result


def best(names,rs):
    return min(names,key=lambda n:(summary(rs[n])['aggregate']['rmse'],summary(rs[n])['aggregate']['mae'],n))


def build_configs(dev):
    configs={'recent_average':{'base':'recent_average','weather':False}}
    for weather in (False,True):
        suffix='weather' if weather else 'no_weather'
        for name in BASE:
            configs[name+'__'+suffix]={'base':name,'weather':weather}
        ridge=best([r+'__'+suffix for r in RIDGES],dev)
        for weight in WEIGHTS:
            name=f'blend_q{int(weight*100)}__{suffix}'
            configs[name]={'base':'blend','ridge':configs[ridge]['base'],'weather':weather,'quantile_weight':weight}
            dev[name]=combine(dev[ridge],dev['quantile_06__'+suffix],weight)
    return configs


def config_predict(config,X,y,Xt,builder,keys):
    if config['base']=='recent_average':
        return builder.baseline(keys),{}
    cols=columns(builder,config['weather'])
    if config['base']=='blend':
        ridge,m1=fit_predict(config['ridge'],X[:,cols],y,Xt[:,cols])
        quant,m2=fit_predict('quantile_06',X[:,cols],y,Xt[:,cols])
        w=config['quantile_weight']
        return (1-w)*ridge+w*quant,{'ridge':m1,'quantile':m2}
    p,m=fit_predict(config['base'],X[:,cols],y,Xt[:,cols])
    return p,{'model':m}


def boundary(builder,cutoff,trainkeys,evalkeys):
    result={'cutoff':str(cutoff),'latest_feature_observation':str(builder.origin_history(cutoff)[0]),
            'training_rows':len(trainkeys),'latest_training_target':max(k[2] for k in trainkeys),
            'first_validation_target':min(k[2] for k in evalkeys),'evaluated_targets':len(evalkeys)}
    assert result['latest_training_target']<result['first_validation_target']
    assert all(date.fromisoformat(k[1]).toordinal()+10<=date.fromisoformat(result['latest_training_target']).toordinal() for k in trainkeys)
    return result


def sensitivity(builder,recovered,config,cutoffs):
    normal_rs,recovered_rs,details=[],[],[]
    for cutoff in cutoffs:
        X,y,tk=builder.training(cutoff);Xt,yt,keys=builder.evaluation(cutoff)
        RX,Ry,Rtk=recovered.training(cutoff);RXt,Ryt,Rkeys=recovered.evaluation(cutoff)
        assert tk==Rtk and keys==Rkeys
        np.testing.assert_array_equal(y,Ry);np.testing.assert_array_equal(yt,Ryt)
        # Same exact targets, config, weather, and cutoff. Inputs alone differ.
        p,_=config_predict(config,X,y,Xt,builder,keys)
        rp,_=config_predict(config,RX,Ry,RXt,recovered,keys)
        normal_rs+=records(keys,yt,p);recovered_rs+=records(keys,Ryt,rp)
        _,groups=recovered.origin_history(cutoff)
        details.append({'cutoff':str(cutoff),'identical_target_keys':True,'identical_labels':True,
                        'recovered_input_rows_at_cutoff':sum('opposite_batch_recovered_input' in r['quality_flags'] for rs in groups.values() for r in rs)})
    return {'unchanged_source_inputs':with_stability(normal_rs),'opposite_batch_recovered_inputs':with_stability(recovered_rs),
            'checks':details,'production_recovery_enabled':False},recovered_rs


def generate(config,builder):
    cutoff=date(2026,10,28)
    X,y,trainkeys=builder.training(cutoff)
    with (ROOT/'holdout/holdout_inputs.csv').open(newline='') as f:
        inputs=list(csv.DictReader(f))
    keys=[(r['sensor_id'],str(cutoff),r['target_date'],(date.fromisoformat(r['target_date'])-cutoff).days) for r in inputs]
    Xt=np.asarray([builder.features(k[0],cutoff,k[3]) for k in keys],float)
    pred,fitted=config_predict(config,X,y,Xt,builder,keys)
    rows=[]
    for k,p in zip(keys,pred):
        value=round(float(p),6)
        rows.append({'sensor_id':k[0],'target_date':k[2],'predicted_pm25':value,'hazardous':int(value>=165)})
    ForecastLookup().validate_rows(rows)
    path=OUT/'candidate_predictions.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['sensor_id','target_date','predicted_pm25','hazardous'])
        writer.writeheader();writer.writerows(rows)
    ForecastLookup(path)  # Verify persisted CSV independently of in-memory rows.
    joblib.dump({'config':config,'feature_columns':columns(builder,config['weather']),
                 'feature_names':builder.names,'estimators':fitted,'training_target_end':max(k[2] for k in trainkeys)},OUT/'selected_model.joblib')
    return {'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'rows':150,'hazardous_predictions':sum(r['hazardous'] for r in rows),
            'model_config':config,'source_mode':'metadata_authoritative','conversion':'epa_2012_inverse',
            'source_counts':{'batch_1_sensors':8,'batch_2_sensors':7},'opposite_batch_recovery':False,
            'cutoff':'2026-10-28','latest_actual_observation_used':'2026-10-27','delay_days':1,
            'holdout_weather_used':config['weather'],'event_submitted':False}


def render(report):
    lines=['# Metadata-compliant forecast evaluation','','Same four development cutoffs and conservative one-day delay as Sprint 1. All targets use metadata-selected source plus legacy EPA inversion. Reserved block is excluded from selection, but was previously inspected in Sprint 1 and supplied external review.','',
        '| Development model | N | MAE | RMSE | Recall | Precision | FP | FN | Fold RMSE SD |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):return 'undefined' if x is None else f'{x:.4f}'
    for name,stat in report['development'].items():
        m=stat['aggregate']
        lines.append(f"| {name} | {m['n']} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['recall'])} | {fmt(m['precision'])} | {m['fp']} | {m['fn']} | {fmt(stat['stability']['fold_rmse_std'])} |")
    lines+=['',f"Selected on development: **{report['selected_model']}**.",'',
        '| Reserved model | N | MAE | RMSE | Recall | Precision | FP | FN |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,s in report['reserved'].items():
        m=s['aggregate'];lines.append(f"| {name} | {m['n']} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['recall'])} | {fmt(m['precision'])} | {m['fp']} | {m['fn']} |")
    for split,stats in [('Development',report['development'][report['selected_model']]),('Reserved',report['reserved'][report['selected_model']])]:
        lines+=['',f'## {split}: selected model by horizon','','| H | N | MAE | RMSE | Recall | Precision | FP | FN |','|---:|---:|---:|---:|---:|---:|---:|---:|']
        for h,m in stats['per_horizon'].items():
            lines.append(f"| {h} | {m['n']} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['recall'])} | {fmt(m['precision'])} | {m['fp']} | {m['fn']} |")
    lines+=['','## Fixed-target source recovery sensitivity','','| Split / Inputs | N | MAE | RMSE | Recall | FP | FN |','|---|---:|---:|---:|---:|---:|---:|']
    for split,s in report['recovery'].items():
        for name in ('unchanged_source_inputs','opposite_batch_recovered_inputs'):
            m=s[name]['aggregate'];lines.append(f"| {split} / {name} | {m['n']} | {fmt(m['mae'])} | {fmt(m['rmse'])} | {fmt(m['recall'])} | {m['fp']} | {m['fn']} |")
    lines+=['','Recovery never changes training/validation labels or target-key coverage and is NOT enabled in the candidate. Historical target weather is an oracle-weather proxy; no archived issue-time forecasts are available. Extreme valid readings were retained. Hazard flags always equal predicted concentration >=165.','','## Candidate manifest','','```json',json.dumps(report['candidate'],indent=2),'```']
    (OUT/'evaluation.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--promote',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    builder=FeatureBuilder(load_sources('metadata_authoritative'),load_weather(),delay=1)
    dev={'recent_average':[]};boundaries=[]
    for cutoff in DEV:
        X,y,tk=builder.training(cutoff);Xt,yt,keys=builder.evaluation(cutoff)
        boundaries.append(boundary(builder,cutoff,tk,keys))
        dev['recent_average']+=records(keys,yt,builder.baseline(keys))
        for weather in (False,True):
            suffix='weather' if weather else 'no_weather';cols=columns(builder,weather)
            for name in BASE:
                p,_=fit_predict(name,X[:,cols],y,Xt[:,cols])
                dev.setdefault(name+'__'+suffix,[]).extend(records(keys,yt,p))
        print('Development cutoff complete:',cutoff,flush=True)
    configs=build_configs(dev)
    chosen=best(list(configs),dev)
    lock={'selected_model':chosen,'config':configs[chosen],
          'criterion':'Pooled development RMSE then MAE, no reserved-block selection',
          'development_cutoffs':[str(x) for x in DEV],'reserved_cutoff':str(FINAL)}
    (OUT/'selection_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    print('Development selection locked:',json.dumps(lock),flush=True)
    # Only AFTER locking selected config access reserved block for reporting.
    X,y,tk=builder.training(FINAL);Xt,yt,keys=builder.evaluation(FINAL)
    boundaries.append(boundary(builder,FINAL,tk,keys))
    reserved={}
    for name in dict.fromkeys(['recent_average','ridge_100__weather',chosen]):
        p,_=config_predict(configs[name],X,y,Xt,builder,keys)
        reserved[name]=records(keys,yt,p)
    recovered=FeatureBuilder(builder.rows,load_weather(),delay=1,recovery_rows=opposite_sources())
    recovery_dev,rd=sensitivity(builder,recovered,configs[chosen],DEV)
    recovery_final,rf=sensitivity(builder,recovered,configs[chosen],[FINAL])
    report={'versions':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'lightgbm':lgb.__version__},
            'selection':lock,'selected_model':chosen,'configs':configs,
            'development':{name:with_stability(rs) for name,rs in dev.items()},
            'reserved':{name:with_stability(rs) for name,rs in reserved.items()},
            'recovery':{'development':recovery_dev,'reserved':recovery_final},'boundaries':boundaries}
    # Diagnostics are reports, never post-hoc exclusions or threshold tuning.
    missed=[r for r in dev[chosen]+reserved[chosen] if r['actual']>=165 and r['predicted']<165]
    report['missed_hazardous_events']=missed
    report['hazard_diagnostic']={'missed_count':len(missed),'missed_actual_range':[min(r['actual'] for r in missed),max(r['actual'] for r in missed)] if missed else [],
        'missed_prediction_range':[min(r['predicted'] for r in missed),max(r['predicted'] for r in missed)] if missed else [],
        'interpretation':'Forecasts smooth rare high concentrations; available covariates did not establish a reliable trigger. Causes of individual spikes are unknown.'}
    report['input_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('sensors','weather','holdout') for p in sorted((ROOT/folder).glob('*.csv'))}
    report['candidate']=generate(configs[chosen],FeatureBuilder(builder.rows,load_weather(True),1))
    (OUT/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    render(report)
    with (OUT/'backtest_predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['split','model','sensor_id','cutoff','target_date','horizon','actual','predicted']);writer.writeheader()
        for split,source in [('development',dev),('reserved',reserved),('recovery_development',{'selected_recovery':rd}),('recovery_reserved',{'selected_recovery':rf})]:
            for name,rs in source.items():writer.writerows(dict(split=split,model=name,**r) for r in rs)
    for split,stats in [('development',report['development']),('reserved',report['reserved'])]:
        for name,s in stats.items(): print(split,name,json.dumps(s['aggregate']),flush=True)
    if args.promote:
        # Staged bytes validated; atomic replace only at successful completion.
        target_csv = ROOT/'models/predictions.csv' if (ROOT/'models').is_dir() else ROOT/'predictions.csv'
        target_manifest = ROOT/'models/prediction_manifest.json' if (ROOT/'models').is_dir() else ROOT/'prediction_manifest.json'
        temp=target_csv.with_suffix('.csv.next');shutil.copyfile(staged,temp);temp.replace(target_csv)
        target_manifest.write_text(json.dumps(report['candidate'],indent=2)+'\n')
        print('Validated metadata-compliant candidate promoted; previous checkpoint retained.',flush=True)
    else:print('Validated replacement staged only; existing root candidate retained.',flush=True)

if __name__=='__main__':main()
