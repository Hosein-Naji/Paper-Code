"""Dated next-complete-ISO-week labels and frozen p@q, after user release."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .common import *
from .calendar_metrics import sessions
from .inference import stationary_indices,summarize_draws

def dated_events(factors,signals,p_high,event_map):
    dates=pd.DatetimeIndex(factors.index);iso=dates.isocalendar();cal=sessions(str(dates.min().year-1)+'-12-20',str(dates.max().year+1)+'-01-07')
    ci=cal.isocalendar();weeks={}
    for (y,w),g in factors.assign(yy=iso.year.to_numpy(),ww=iso.week.to_numpy()).groupby(['yy','ww'],sort=False):
        expected=cal[(ci.year.to_numpy()==y)&(ci.week.to_numpy()==w)]
        if pd.DatetimeIndex(g.index).equals(expected):weeks[(int(y),int(w))]=g
    records=[];excluded=[]
    for s,p in zip(signals,p_high):
        s=pd.Timestamp(s);monday=s-pd.Timedelta(days=s.weekday())+pd.Timedelta(days=7);key=tuple(map(int,monday.isocalendar()[:2]))
        if key not in weeks:excluded.append(dict(signal=str(s.date()),reason='next ISO week incomplete or beyond endpoint'));continue
        g=weeks[key];rv=float(np.square(g.market_excess_return.to_numpy()).sum())
        records.append(dict(signal=s,cutoff=s,target_first=g.index[0],target_end=g.index[-1],target_days=len(g),
            p_low=1-float(p),p_high=float(p),raw_forecast=(1-p)*event_map['q'][0]+p*event_map['q'][1],
            next_rv=rv,event=int(rv>event_map['threshold']),high_state=bool(p>.5)))
    return pd.DataFrame(records),excluded

def metrics(events,training_rate,reps=10000):
    p=events.raw_forecast.to_numpy(float);y=events.event.to_numpy(int);n=len(y);bins=[]
    for i in range(10):
        mask=(p>=i/10)&((p<(i+1)/10) if i<9 else (p<=1));bins.append(dict(lo=i/10,hi=(i+1)/10,n=int(mask.sum()),
            mean_forecast=p[mask].mean() if mask.any() else None,event_rate=y[mask].mean() if mask.any() else None))
    rng=np.random.default_rng(881);samples=np.full(reps,np.nan)
    for i in range(reps):
        if i%100==0:check_stop()
        ids=stationary_indices(n,n,rng,13)
        if len(np.unique(y[ids]))==2:samples[i]=roc_auc_score(y[ids],p[ids])
    return dict(n=n,events=int(y.sum()),AUC=roc_auc_score(y,p) if len(np.unique(y))==2 else None,AUC_time_only=summarize_draws(samples),
        AUC_reps=reps,AUC_block=13,Brier=float(np.mean((p-y)**2)),constant_Brier=float(np.mean((training_rate-y)**2)),
        constant_training_rate=training_rate,reliability=bins,forecast='p_t @ q, no extra transition; RL z unchanged')

def generate(panel,root):
    dest=root/'forecast';dest.mkdir(exist_ok=True);event=read(PARENT/'final_hmm/EVENT_MAP.json')
    final_f=panel.f.loc['2020-01-01':'2026-06-30'];sig=panel.dates[panel.valid];p=panel.p_high[panel.valid]
    identity=object_hash(dict(panel=panel.signature,event=event,implementation=sha(__file__)))
    if (dest/'COMPLETE.json').exists():
        from .storage import verify_complete
        if verify_complete(dest)['identity']!=identity:raise ValueError('Forecast identity differs')
        return
    events,excluded=dated_events(final_f,sig,p,event)
    restart=read(PARENT/'final_hmm/FORWARD_RESTART.json');events['z']=(events.p_high-restart['z_mean'])/restart['z_scale']
    result=metrics(events,event['event_rate']);check_stop()
    csv_save(dest/'DATED_EVENTS.csv',events);save(dest/'EDGE_EXCLUSIONS.json',excluded);save(dest/'METRICS.json',result)
    states=[]
    for high in (False,True):
        g=events.loc[events.high_state==high];states.append(dict(high_state=high,n=len(g),events=int(g.event.sum()),
            event_rate=g.event.mean() if len(g) else None,mean_next_rv=g.next_rv.mean() if len(g) else None))
    csv_save(dest/'STATE_GROUPS.csv',pd.DataFrame(states))
    from .storage import complete_path
    complete_path(dest,identity,('DATED_EVENTS.csv','METRICS.json','EDGE_EXCLUSIONS.json','STATE_GROUPS.csv'))
