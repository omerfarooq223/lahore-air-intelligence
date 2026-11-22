"""Direct-horizon examples with explicit observation and training-label cutoffs."""
import csv
import math
from datetime import date, datetime, timedelta, timezone
import numpy as np
from data_pipeline import ROOT, PKT, read_daily, clean_at_cutoff

START=date(2026,7,1)
SENSORS=[f'S{i:02d}' for i in range(1,16)]


def load_sources(mode):
    if mode=='metadata_authoritative':
        return read_daily()
    if mode=='metadata_verified':
        return [r for r in read_daily() if r['unit']=='PM2.5']
    if mode!='batch1_provisional':
        raise ValueError(mode)
    with (ROOT/'weather/sensor_metadata.csv').open(newline='') as f:
        md={r['sensor_id']:r for r in csv.DictReader(f)}
    out=[]
    with (ROOT/'sensors/batch_1_sensor_data.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            dt=datetime.fromisoformat(r['timestamp']).replace(tzinfo=timezone.utc).astimezone(PKT)
            raw=float(r['reading_value'])
            assert math.isfinite(raw) and (raw>=0 or raw==-999)
            out.append({'sensor_id':r['sensor_id'],'area':md[r['sensor_id']]['area'],
                        'batch':'batch_1','date':dt.date(),'raw_timestamp':r['timestamp'],
                        'raw_value':raw,'unit':'PM2.5','pm25':None if raw==-999 else raw,
                        'quality_flags':['sentinel'] if raw==-999 else []})
    assert len(out)==len({(r['sensor_id'],r['date']) for r in out})==1800
    return out


def load_weather(include_holdout=False):
    result={}
    files=['weather/weather_history.csv']
    if include_holdout:
        files.append('holdout/holdout_weather.csv')
    for path in files:
        with (ROOT/path).open(newline='') as f:
            for r in csv.DictReader(f):
                day=date.fromisoformat(r['date'])
                assert day not in result
                result[day]=[float(r[k]) for k in ('temp_c','humidity_pct','wind_kmh')]
    return result


class FeatureBuilder:
    def __init__(self,rows,weather,delay=1,include_weather=True,recovery_rows=None):
        self.rows=rows
        self.include_weather=include_weather
        self.recovery_rows=recovery_rows
        self.weather=weather
        self.delay=delay
        self.sensors=sorted({r['sensor_id'] for r in rows})
        with (ROOT/'weather/sensor_metadata.csv').open(newline='') as f:
            self.metadata_batch2={r['sensor_id']:int(r['batch']=='batch_2') for r in csv.DictReader(f)}
        self.cache={}
        self.names=['horizon','target_day_index','target_weekday_sin','target_weekday_cos',
                    'temp','humidity','wind','humidity_squared','inverse_wind','temp_humidity',
                    'last_valid','lag1','lag3','lag7','mean7','mean14','mean30','std7',
                    'mean7_minus_mean14','latest_age','missing_days7','city_mean7',
                    'metadata_batch2_indicator']+['sensor_'+s for s in SENSORS]
        if not self.include_weather:
            self.names=[name for i,name in enumerate(self.names) if not 4<=i<10]

    def origin_history(self,origin):
        available=origin-timedelta(days=self.delay)
        if origin not in self.cache:
            clean=clean_at_cutoff(self.rows,available)
            if self.recovery_rows is not None:
                opposite={(r['sensor_id'],r['date']):r for r in clean_at_cutoff(self.recovery_rows,available)}
                for r in clean:
                    other=opposite.get((r['sensor_id'],r['date']))
                    # Recover only sentinel inputs, never confirmed/suspected hardware faults.
                    # Authoritative raw/source fields stay unchanged; recovery is explicit.
                    if r['pm25'] is None and 'sentinel' in r['quality_flags'] and other is not None and other['pm25'] is not None:
                        r['pm25']=other['pm25']
                        r['quality_flags'].append('opposite_batch_recovered_input')
                        r['recovery_source_file']=other['source_file']
                        r['recovery_conversion_id']=other['conversion_id']
            groups={sid:sorted([r for r in clean if r['sensor_id']==sid],key=lambda r:r['date']) for sid in self.sensors}
            self.cache[origin]=(available,groups)
        return self.cache[origin]

    def features(self,sid,origin,horizon):
        assert 1<=horizon<=10
        available,groups=self.origin_history(origin)
        target=origin+timedelta(days=horizon)
        valid=[r for r in groups[sid] if r['pm25'] is not None]
        assert all(r['date']<=available for rs in groups.values() for r in rs)
        vals={r['date']:r['pm25'] for r in valid}
        nan=float('nan')
        def window(n):
            return [r['pm25'] for r in valid if r['date']>available-timedelta(days=n)]
        def mean(n):
            w=window(n)
            return float(np.mean(w)) if w else nan
        city=[r['pm25'] for rs in groups.values() for r in rs if r['pm25'] is not None and r['date']>available-timedelta(days=7)]
        temp,humidity,wind=self.weather[target]
        angle=2*math.pi*target.weekday()/7
        latest=valid[-1] if valid else None
        w7=window(7)
        v=[horizon,(target-START).days,math.sin(angle),math.cos(angle),
           temp,humidity,wind,humidity**2/100,1/(1+wind),temp*humidity/100,
           latest['pm25'] if latest else nan,vals.get(available-timedelta(days=1),nan),
           vals.get(available-timedelta(days=3),nan),vals.get(available-timedelta(days=7),nan),
           mean(7),mean(14),mean(30),float(np.std(w7)) if w7 else nan,
           mean(7)-mean(14),(available-latest['date']).days if latest else nan,
           7-len(w7),float(np.mean(city)) if city else nan,self.metadata_batch2[sid]]
        v += [int(sid==s) for s in SENSORS]
        if not self.include_weather:
            v=[value for i,value in enumerate(v) if not 4<=i<10]
        assert len(v)==len(self.names)
        return v

    def training(self,cutoff):
        # Conservative release rule applies to labels too. Entire 10-day window
        # must end before the final training label date (purged block boundary).
        label_end=cutoff-timedelta(days=self.delay)
        labels={(r['sensor_id'],r['date']):r['pm25'] for r in clean_at_cutoff(self.rows,label_end)}
        X,y,keys=[],[],[]
        origin=START+timedelta(days=30)
        last_origin=label_end-timedelta(days=10)
        while origin<=last_origin:
            for sid in self.sensors:
                for h in range(1,11):
                    target=origin+timedelta(days=h)
                    value=labels.get((sid,target))
                    if value is None:
                        continue
                    assert target<=label_end and origin-timedelta(days=self.delay)<target
                    X.append(self.features(sid,origin,h)); y.append(value)
                    keys.append((sid,str(origin),str(target),h))
            origin+=timedelta(days=1)
        return np.asarray(X,float),np.asarray(y,float),keys

    def evaluation(self,cutoff):
        labels={(r['sensor_id'],r['date']):r['pm25'] for r in clean_at_cutoff(self.rows,cutoff+timedelta(days=10))}
        X,y,keys=[],[],[]
        for sid in self.sensors:
            for h in range(1,11):
                target=cutoff+timedelta(days=h)
                value=labels.get((sid,target))
                if value is None:
                    continue
                X.append(self.features(sid,cutoff,h)); y.append(value)
                keys.append((sid,str(cutoff),str(target),h))
        return np.asarray(X,float),np.asarray(y,float),keys

    def baseline(self,keys):
        values=[]
        for sid,origin,_,_ in keys:
            _,groups=self.origin_history(date.fromisoformat(origin))
            valid=[r['pm25'] for r in groups[sid] if r['pm25'] is not None]
            assert valid
            values.append(float(np.mean(valid[-7:])))
        return np.asarray(values)
