"""Descriptive saved-account grouping with common, signal-time actual p_high."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .common import *

def groups(p,cutoffs):
    q1,q2=cutoffs
    return ('low' if p<=.5 else 'high', 'low' if p<=q1 else 'middle' if p<=q2 else 'high')

def holdings_summary(h,defensive):
    h=np.asarray(h,float);e=float(h[:13].sum());shape=h[:13]/e if e>1e-12 else None
    return dict(exposure=e,cash=float(h[-1]),Treasury=float(h[12]),defensive_wealth=float(h[defensive].sum()),
        defensive_within_risky=float(shape[defensive].sum()) if shape is not None else None,
        risky_HHI=float(shape@shape) if shape is not None else None,whole_HHI=float(h@h),zero_exposure=int(shape is None))

def records(daily,decisions,market,definition):
    d=daily.copy();d['date']=pd.to_datetime(d.date);d=d.set_index('date',drop=False)
    p=market.copy();p['signal']=pd.to_datetime(p.signal);p=p.set_index('signal')
    signals=pd.DatetimeIndex(p.index);defensive=[definition['sleeves'].index(s) for s in definition['defensive_sleeves']]
    rows=[];association=[];interval_rows=[];partial=[]
    for _,dec in decisions.iterrows():
        s=pd.Timestamp(dec.signal)
        if s not in p.index:raise ValueError('Missing common actual probability at decision')
        high=float(p.loc[s,'p_high']);binary,tercile=groups(high,definition['p_terciles'])
        loc=signals.get_loc(s);next_signal=signals[loc+1] if loc+1<len(signals) else None
        ex=pd.to_datetime(dec.execution_close)
        actual=d.loc[ex,'holdings'] if pd.notna(ex) and ex in d.index else None
        mask=(d.index>s)&(d.index<=next_signal) if next_signal is not None else (d.index>s)
        interval=d.loc[mask];complete=next_signal is not None and next_signal in d.index
        detail=dict(signal=s,p_high=high,binary=binary,tercile=tercile,next_signal=next_signal,
            return_first=interval.index[0] if len(interval) else None,return_last=interval.index[-1] if len(interval) else None,
            return_days=len(interval),complete=complete,cutoff=s,includes_execution_day_old_holdings=True)
        if complete:
            net=float(np.prod(1+interval.net_return)-1);rf=float(np.prod(1+interval.RF)-1)
            detail.update(net_return=net,excess_return=net-rf,downside_net=min(net,0),
                interval_turnover=float(interval.turnover_weight_distance.sum()),interval_fee_fractions=float(interval.fee_fraction_pretrade_wealth.sum()),
                interval_fee_dollars=float(interval.fee_dollars.sum()))
        else:partial.append(detail.copy())
        interval_rows.append(detail)
        skipped=bool(dec.skipped_no_order);expired=bool(dec.expired)
        for stage,h in [('current_signal',dec.current_holdings),('proposed_target',dec.proposed_effective_target),('actual_next_close',actual)]:
            if h is None:continue
            values=holdings_summary(h,defensive)
            common=dict(signal=s,p_high=high,stage=stage,ordered=not skipped and not expired,skipped=skipped,expired=expired,
                actual_order_at_next_close=bool(d.loc[ex,'executed_order']) if pd.notna(ex) and ex in d.index else False)
            for scheme,group in [('binary',binary),('training_tercile',tercile)]:rows.append(dict(**common,scheme=scheme,group=group,**values))
            association.append(dict(**common,**values))
    opening=int((d.index<=signals[0]).sum()) if len(signals) else len(d)
    return pd.DataFrame(rows),pd.DataFrame(association),pd.DataFrame(interval_rows),dict(opening_unmatched_days=opening,final_partial_intervals=len(partial),
        final_partial_days=sum(x['return_days'] for x in partial),decision_count=len(decisions))

def summarize(rows,intervals):
    result=[]
    for scheme,names,col in [('binary',('low','high'),'binary'),('training_tercile',('low','middle','high'),'tercile')]:
        for name in names:
            ints=intervals.loc[(intervals[col]==name)&intervals.complete]
            for stage in ('current_signal','proposed_target','actual_next_close'):
                g=rows.loc[(rows.scheme==scheme)&(rows['group']==name)&(rows.stage==stage)]
                row=dict(scheme=scheme,group=name,stage=stage,n=len(g),zero_exposure_exclusions=int(g.zero_exposure.sum()),
                    orders=int(g.ordered.sum()),skips=int(g.skipped.sum()),expiries=int(g.expired.sum()),actual_orders=int(g.actual_order_at_next_close.sum()),
                    complete_intervals=len(ints),interval_return_units='native simple return; no annualization or disjoint wealth')
                for field in ('exposure','cash','Treasury','defensive_wealth','defensive_within_risky','risky_HHI','whole_HHI'):
                    row[field]=float(g[field].mean()) if g[field].notna().any() else None
                    row[field+'_defined']=int(g[field].notna().sum())
                for field in ('net_return','excess_return','downside_net','interval_turnover','interval_fee_fractions','interval_fee_dollars'):
                    row['mean_'+field]=float(ints[field].mean()) if len(ints) else None
                result.append(row)
    return result

def association_summary(frame):
    rows=[]
    for stage in ('current_signal','proposed_target','actual_next_close'):
        q=frame.loc[frame.stage==stage];p=q.p_high.to_numpy();e=q.exposure.to_numpy()
        defined=len(q)>=3 and p.std()>1e-12 and e.std()>1e-12
        rows.append(dict(stage=stage,n=len(q),Pearson=float(np.corrcoef(p,e)[0,1]) if defined else None,
            Spearman=float(spearmanr(p,e).statistic) if defined else None,
            undefined_reason=None if defined else 'constant or sparse; SD<=1e-12 or n<3',interpretation='descriptive association, not causal timing'))
    return rows

def generate(root,dest,market,definition,seeds=SAC_SEEDS):
    all_rows=[];associations=[];edges=[]
    for seed in seeds:
        for arm in ARMS:
            base=root/'jobs'/f'SAC__s{seed}__{arm}'/'evaluation/fee0.001_bandNone'
            daily=pd.read_parquet(base/'daily_path.parquet');dec=pd.read_parquet(base/'decisions.parquet')
            rows,assoc,ints,edge=records(daily,dec,market,definition)
            all_rows += [dict(seed=seed,arm=arm,**r) for r in summarize(rows,ints)]
            associations += [dict(seed=seed,arm=arm,**r) for r in association_summary(assoc)]
            edges.append(dict(seed=seed,arm=arm,**edge))
            csv_save(dest/f'CONDITIONAL_INTERVALS_s{seed}_{arm}.csv',ints)
            csv_save(dest/f'CONDITIONAL_SIGNAL_RECORDS_s{seed}_{arm}.csv',rows)
    frame=pd.DataFrame(all_rows);csv_save(dest/'CONDITIONAL_BEHAVIOR.csv',frame)
    csv_save(dest/'SCORE_EXPOSURE_ASSOCIATIONS.csv',pd.DataFrame(associations));csv_save(dest/'CONDITIONAL_EDGES.csv',pd.DataFrame(edges))
    paired=[]
    fields=['exposure','cash','Treasury','defensive_wealth','defensive_within_risky','risky_HHI','whole_HHI','mean_net_return','mean_excess_return']
    for a,b in [('Bz','B'),('BXz','BX')]:
        left=frame.loc[frame.arm==a];right=frame.loc[frame.arm==b]
        m=left.merge(right,on=['seed','scheme','group','stage'],suffixes=('_a','_b'),validate='one_to_one')
        for _,r in m.iterrows():paired.append(dict(seed=r.seed,contrast=a+'-'+b,scheme=r.scheme,group=r['group'],stage=r.stage,
            **{field:r[field+'_a']-r[field+'_b'] if pd.notna(r[field+'_a']) and pd.notna(r[field+'_b']) else None for field in fields}))
    pairs=pd.DataFrame(paired);csv_save(dest/'CONDITIONAL_PAIRED_DIFFERENCES.csv',pairs)
    summary=[]
    for keys,g in pairs.groupby(['contrast','scheme','group','stage']):
        for field in fields:
            q=g[field].dropna();summary.append(dict(zip(['contrast','scheme','group','stage'],keys),metric=field,
                n=len(q),mean=q.mean() if len(q) else None,SD=q.std(ddof=1) if len(q)>1 else None,
                minimum=q.min() if len(q) else None,maximum=q.max() if len(q) else None))
    csv_save(dest/'CONDITIONAL_CROSS_SEED_DISPERSION.csv',pd.DataFrame(summary))
