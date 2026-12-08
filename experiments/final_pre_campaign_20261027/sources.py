"""Coverage/provenance only after 2019; never compute investment outcomes here."""
import io
import time
import urllib.request
import traceback
import numpy as np
import pandas as pd
from .common import *

def acquire(registry_name='ACQUISITION.json'):
    dest=OUT/'sources';dest.mkdir(parents=True,exist_ok=True)
    registry=dest/registry_name
    if registry.exists():raise RuntimeError('Preserve requests; no automatic repeat')
    urls=[('VUSTX.json','https://query1.finance.yahoo.com/v8/finance/chart/VUSTX?period1=1704067200&period2=1782864000&interval=1d&events=div%2Csplits&includeAdjustedClose=true')]
    urls += [(s+'.csv',f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}&cosd=2024-01-01&coed=2026-06-30') for s in ('VIXCLS','BAA10Y','T10Y2Y')]
    records=[]
    for name,url in urls:
        t=time.perf_counter();r=dict(file=name,url=url,retrieved_utc=utc())
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req,timeout=15) as f:body=f.read();r['http_status']=f.status
            atomic_bytes(dest/name,body);r.update(status='ACQUIRED',bytes=len(body),sha256=sha(dest/name))
        except Exception as e:r.update(status='FAILED',error=repr(e))
        r['seconds']=time.perf_counter()-t;records.append(r);save(registry,records);print(clean(r),flush=True)
    reconcile()

def yahoo(path):
    result=read(path)['chart']['result'][0]
    index=pd.to_datetime(result['timestamp'],unit='s',utc=True).tz_convert(None).normalize()
    q=result['indicators']['quote'][0];a=result['indicators']['adjclose'][0]['adjclose']
    frame=pd.DataFrame({'close':q['close'],'adjusted_close':a},index=index)
    frame=frame[~frame.index.duplicated()].sort_index()
    return frame,result.get('events',{})

def fred(path,sid):
    df=pd.read_csv(path);dc='observation_date' if 'observation_date' in df else 'DATE'
    return pd.Series(pd.to_numeric(df[sid],errors='coerce').to_numpy(),index=pd.to_datetime(df[dc])).sort_index()

def acquire_fred_tables():
    """Documented alternate provider endpoint after graph CSV transport timeout."""
    import re
    dest=OUT/'sources';registry=dest/'ACQUISITION_FRED_TABLES.json'
    if registry.exists():raise RuntimeError('Alternate endpoint already attempted')
    rows=[]
    for sid in ('VIXCLS','BAA10Y','T10Y2Y'):
        url=f'https://fred.stlouisfed.org/data/{sid}'
        row=dict(series=sid,url=url,utc=utc())
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20) as f:body=f.read()
            raw=dest/(sid+'_table.html');atomic_bytes(raw,body)
            # The provider table exposes date/value as adjacent cells, with
            # optional markup between. Preserve exact provider HTML as evidence.
            text=re.sub(r'<[^>]+>',' ',body.decode('utf-8'));pairs=re.findall(r'(\d{4}-\d\d-\d\d)\s+([+-]?\d+(?:\.\d+)?|\.)\b',text)
            if not pairs:raise ValueError('No dated numerical provider table rows parsed')
            frame=pd.DataFrame(pairs,columns=['observation_date',sid]);frame=frame.drop_duplicates('observation_date').sort_values('observation_date')
            frame=frame[(frame.observation_date>='2024-01-01')&(frame.observation_date<='2026-06-30')]
            if len(frame)<600:raise ValueError('Provider table incomplete for requested span')
            atomic_bytes(dest/(sid+'.csv'),frame.to_csv(index=False).encode())
            row.update(status='ACQUIRED',raw_sha256=sha(raw),rows=len(frame),sha256=sha(dest/(sid+'.csv')))
        except Exception as e:row.update(status='FAILED',error=repr(e))
        rows.append(row);save(registry,rows);print(row,flush=True)
    reconcile()

def ingest_web_snapshots():
    """Lossless date/value extraction from preserved provider-table web results."""
    import re
    dest=OUT/'sources';records=[]
    for sid in ('VIXCLS','BAA10Y','T10Y2Y'):
        paths=sorted(dest.glob(sid+'_web*snapshot.txt'));values={}
        for path in paths:
            text=path.read_text(encoding='utf-8')
            for date,value in re.findall(r'(\d{4}-\d\d-\d\d)\s*\|\s*([+-]?\d+(?:\.\d+)?|\.)',text):
                if not '2024-01-01'<=date<='2026-06-30':continue
                if date in values and values[date]!=value:raise ValueError('Conflicting provider snapshot observations')
                values[date]=value
        expected=pd.bdate_range('2024-01-01','2026-06-30').strftime('%Y-%m-%d')
        missing=sorted(set(expected)-set(values))
        if missing:raise ValueError(sid+' missing provider rows: '+str(missing[:10]))
        frame=pd.DataFrame({'observation_date':sorted(values),sid:[values[d] for d in sorted(values)]})
        atomic_bytes(dest/(sid+'.csv'),frame.to_csv(index=False).encode())
        records.append(dict(series=sid,url='https://fred.stlouisfed.org/data/'+sid,retrieved_utc=utc(),transport='web tool provider table',
            snapshots={p.name:sha(p) for p in paths},rows=len(frame),sha256=sha(dest/(sid+'.csv')),no_fabrication_or_interpolation=True))
    save(dest/'WEB_ACQUISITION.json',records);reconcile()

def reconcile():
    dest=OUT/'sources';rows=[]
    for sid in ('VUSTX','VIXCLS','BAA10Y','T10Y2Y'):
        path=dest/(sid+('.json' if sid=='VUSTX' else '.csv'))
        if not path.exists():rows.append(dict(series=sid,status='MISSING',required='2024-01-01 through 2026-06-30 including overlap'));continue
        try:
            if sid=='VUSTX':
                new,events=yahoo(path);old,_=yahoo(ROOT/'outputs/final_paper_evaluation/raw/VUSTX_yahoo_chart.json')
                n=new.adjusted_close.pct_change(fill_method=None);o=old.adjusted_close.pct_change(fill_method=None);tol=5e-6
                if not events.get('dividends'):raise ValueError('Distribution events absent; cannot verify adjusted total returns')
                # Audit split-free one-day adjustment against explicit distributions.
                dividends=pd.Series({pd.to_datetime(v['date'],unit='s',utc=True).tz_convert(None).normalize():v['amount'] for v in events['dividends'].values()})
                direct=(new.close+dividends.reindex(new.index).fillna(0))/new.close.shift()-1
                distribution_error=float((n-direct).abs().max())
            else:
                n=fred(path,sid);o=fred(ROOT/f'outputs/final_paper_evaluation/raw/{sid}_FRED.csv',sid);tol=1e-12
                distribution_error=None
            overlap=n.dropna().index.intersection(o.dropna().index)
            overlap=overlap[(overlap>='2024-01-01')&(overlap<='2025-12-31')]
            err=float((n.loc[overlap]-o.loc[overlap]).abs().max()) if len(overlap) else None
            ix=n.loc['2026-01-01':'2026-06-30'].dropna().index
            ok=bool(len(overlap)>450 and err<=tol and len(ix)>110 and ix.max()==pd.Timestamp('2026-06-30'))
            if sid=='VUSTX':ok=ok and distribution_error<5e-5
            rows.append(dict(series=sid,status='RECONCILED' if ok else 'BLOCKED',overlap=len(overlap),max_abs_error=err,tolerance=tol,
                tail_nonmissing=len(ix),last_valid=str(ix.max().date()) if len(ix) else None,distribution_identity_error=distribution_error,
                units='simple adjusted-close total return' if sid=='VUSTX' else 'index' if sid=='VIXCLS' else 'percentage points',sha256=sha(path)))
        except Exception as e:rows.append(dict(series=sid,status='BLOCKED',error=repr(e)))
    save(dest/'RECONCILIATION.json',{'rows':rows,'ready':all(r['status']=='RECONCILED' for r in rows),
        'canonical_data_modified':False,'macro_rule':'past-only fill of levels, then one market-session lag; reconstructed, not verified publication vintages',
        'missing_export':'Yahoo VUSTX daily timestamp/close/adjclose/dividends/splits and FRED VIXCLS/BAA10Y/T10Y2Y observation_date/value, 2024-01-01..2026-06-30'})

def fit_readiness():
    from experiments.foundation_revision_20261024.data import NamedTransform
    from experiments.foundation_revision_20261024.contracts import FEATURES,B_NAMES,SLEEVES
    from experiments.final_methodology_run.data_stage1 import raw_features,weekly_last,weekly_sum
    from experiments.foundation_completion_20261024.hmm import LogStudentHMM,log_forward_backward,emissions
    dest=OUT/'final_hmm';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'ATTEMPT.json').exists():raise RuntimeError('One fixed fit already attempted; preserve evidence')
    save(dest/'ATTEMPT.json',dict(seed=11,pseudocount=.5,cutoff='2019-12-31',utc=utc(),status='STARTED'))
    start=time.perf_counter()
    try:
        ind=pd.read_parquet(ROOT/'artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet').loc['2004-01-02':'2019-12-31',list(SLEEVES[:-1])]
        f=pd.read_parquet(ROOT/'artifacts/four_cell_v2/data/factors_daily.parquet').loc[ind.index]
        frozen=pd.read_parquet(ROOT/'artifacts/regime_allocator_bakeoff/vustx_daily.parquet')
        frozen.index=pd.to_datetime(frozen.date);bond=frozen.vustx_total_return.loc['2004-01-02':'2018-12-31']
        recent,_=yahoo(ROOT/'outputs/final_paper_evaluation/raw/VUSTX_yahoo_chart.json')
        bond=pd.concat([bond,recent.adjusted_close.pct_change(fill_method=None).loc['2019-01-01':'2019-12-31']])
        u=ind.join(bond.rename('VUSTX'));assert u.notna().all().all()
        macro=pd.DataFrame(index=u.index)
        for sid in ('VIXCLS','BAA10Y','T10Y2Y'):
            v=fred(ROOT/f'outputs/final_paper_evaluation/raw/{sid}_FRED.csv',sid).loc['2004-01-02':'2019-12-31'].reindex(u.index)
            macro[sid]=v.ffill().shift(1)
        from .calendar_metrics import sessions
        x,b,v=raw_features(dict(u1=u,factors=f,macro=macro));x=weekly_last(x).loc[:,list(FEATURES)].iloc[1:]
        # Complete ISO weeks only. Calendar lookahead contains no asset values.
        cal=sessions('2019-12-23','2020-01-05');last_iso=x.index[-1].isocalendar()
        tail=cal[(cal.isocalendar().year==last_iso.year)&(cal.isocalendar().week==last_iso.week)]
        if x.index[-1]!=tail[-1]:x=x.iloc[:-1]
        b=weekly_last(b).reindex(x.index).loc[:,list(B_NAMES)]
        # Match the accepted common eligible boundary (July 9, 2004).
        assert x.index.min()==pd.Timestamp('2004-07-09') and x.index.max()<=pd.Timestamp('2019-12-31')
        tx=NamedTransform(FEATURES).fit(x,'2019-12-31');tb=NamedTransform(B_NAMES).fit(b,'2019-12-31');X=tx.apply(x);B=tb.apply(b)
        model=LogStudentHMM(11,.5).fit(X)
        rv=weekly_sum(v).reindex(x.index).to_numpy();out=model.infer(X)
        risks=np.array([np.average(rv,weights=out['filtered'][:,k]) for k in range(2)]);order=np.argsort(risks)
        for name in ('pi','mu','var','nu','log_pi'):setattr(model,name,getattr(model,name)[order])
        model.A=model.A[np.ix_(order,order)];model.log_A=model.log_A[np.ix_(order,order)]
        out=model.infer(X);p=out['filtered'];g=out['smoothed'];ess=g.sum(0)**2/(g*g).sum(0)
        exits=out['counts'][[0,1],[1,0]];ratio=float(risks.max()/risks.min())
        decreases=[t for t in model.trace if t['objective_change'] is not None and t['objective_change']< -1e-5]
        valid=bool(all(np.isfinite(v).all() for v in model.arrays().values()) and (model.var>0).all() and np.max(abs(p.sum(1)-1))<1e-10 and p[:,1].std()>1e-12)
        passed=bool(valid and model.converged and not decreases and (ess>=20).all() and (exits>=2).all() and ratio>=1.25)
        z=(p[:,1]-p[:,1].mean())/p[:,1].std()
        for name,data in [('model',model.arrays()),('X_transform',tx.arrays()),('B_transform',tb.arrays()),('inputs',dict(X=X,B=B,z=z))]:np.savez(dest/(name+'.npz'),**data)
        pd.DataFrame(dict(signal_date=x.index,p_low=p[:,0],p_high=p[:,1],z=z)).to_parquet(dest/'training_signals.parquet',index=False)
        pd.DataFrame(dict(signal=x.index[:-1],next_signal=x.index[1:])).to_csv(dest/'valid_transitions.csv',index=False)
        u.to_parquet(dest/'daily_risky_training.parquet');f.to_parquet(dest/'daily_factors_training.parquet')
        x.to_parquet(dest/'raw_weekly_X.parquet');b.to_parquet(dest/'raw_weekly_B.parquet')
        save(dest/'TRACE.json',model.trace)
        save(dest/'FORWARD_RESTART.json',dict(terminal_filtered=p[-1],terminal_log_filtered=out['log_filtered'][-1],last_signal=str(x.index[-1].date()),z_mean=float(p[:,1].mean()),z_scale=float(p[:,1].std()),model_sha256=sha(dest/'model.npz')))
        labels=np.arange(len(x)-1);threshold=float(pd.Series(rv[1:]).quantile(.8));event=rv[1:]>threshold
        q=np.array([np.average(event,weights=p[:-1,k]) for k in range(2)])
        save(dest/'EVENT_MAP.json',dict(threshold=threshold,quantile=.8,horizon='next ISO week market excess squared-return sum',q=q,
            weights='current filtered state at event-origin signal; forecast = p_t @ q, no extra transition',training_labels=len(labels),event_rate=float(event.mean()),
            eligibility='both origin and next full ISO-week end <= 2019-12-31',authority='foundation_revision_20261024/regime.py; repaired clock in WO001–005'))
        save(dest/'RESULT.json',dict(status='PASS' if passed else 'SCIENTIFIC_BLOCKER',passed=passed,valid=valid,converged=model.converged,iterations=len(model.trace),
            state_ESS=ess,expected_exits_excluding_prior=exits,occupancy=g.sum(0),risk_ratio=ratio,state_risk=risks[order],scales=model.var,nu=model.nu,A=model.A,
            objective_decreases=decreases,signals=len(x),valid_transitions=len(x)-1,development_valid_transitions=494,
            first=str(x.index[0].date()),last=str(x.index[-1].date()),training_only=True,seconds=time.perf_counter()-start,
            support_authority='outputs/foundation_completion_20261024/amendments/regime_repair_and_MAP05.json',
            files={p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name not in ('RESULT.json','ATTEMPT.json')}))
    except Exception as e:
        save(dest/'FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc()));raise

def feature_audit():
    from experiments.rl_calibration_20261026.environment import Panel
    from experiments.foundation_revision_20261024.contracts import FEATURES,B_NAMES
    p=Panel();b=pd.read_parquet(ROOT/'outputs/foundation_revision_20261024/data/C2004/weekly_B.parquet').loc[p.dates,list(B_NAMES)]
    x=pd.read_parquet(ROOT/'outputs/foundation_revision_20261024/data/C2004/weekly_X.parquet').loc[p.dates,list(FEATURES)]
    rows=[]
    for label,m in [('training',p.train),('validation',p.valid)]:
        for bn,xn in [('avg_corr_63','avg_corr63'),('pc1_share_63','pc1_share63'),('market_vol21','market_log_rv21'),('market_vol63','market_log_rv63')]:
            i=list(B_NAMES).index(bn);j=list(FEATURES).index(xn);rawb=b.loc[m,bn].to_numpy();rawx=x.loc[m,xn].to_numpy()
            transformed=np.log(rawb**2/252) if bn.startswith('market_vol') else rawb
            rows.append(dict(partition=label,B=bn,X=xn,raw_relation='log(B^2/252)' if bn.startswith('market_vol') else 'identity',
                max_abs_raw_relation_error=float(abs(transformed-rawx).max()),raw_correlation=float(np.corrcoef(rawb,rawx)[0,1]),
                max_abs_standardized_difference=float(abs(p.B[m,i]-p.X[m,j]).max()),standardized_equal=bool(np.array_equal(p.B[m,i],p.X[m,j]))))
    save(OUT/'FEATURE_OVERLAP.json',dict(rows=rows,stored_first_layer_weights=60*128,active_first_layer_connections={a:(17+(17 if 'X' in a else 0)+(1 if a.endswith('z') else 0)+14)*128 for a in ARMS},
        total_vs_excess='B volatility uses market total return; X log RV uses market excess squared return',features_removed=False))

def coverage_only():
    """Endpoint/join/schema checks, no post-2019 features or strategy outcomes."""
    from .calendar_metrics import sessions
    from experiments.foundation_revision_20261024.contracts import SLEEVES
    cal=sessions('2020-01-01','2026-06-30');tail=cal[cal>='2026-01-01']
    inds=pd.read_parquet(ROOT/'artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet').loc[cal,list(SLEEVES[:-1])]
    fac=pd.read_parquet(ROOT/'artifacts/four_cell_v2/data/factors_daily.parquet').loc[cal,['market_excess_return','market_total_return','risk_free_return']]
    price,events=yahoo(OUT/'sources/VUSTX.json');ret=price.adjusted_close.pct_change(fill_method=None).reindex(tail)
    old,_=yahoo(ROOT/'outputs/final_paper_evaluation/raw/VUSTX_yahoo_chart.json');oldret=old.adjusted_close.pct_change(fill_method=None).reindex(cal[cal<'2026-01-01'])
    checks=dict(final_sessions=len(cal),tail_sessions=len(tail),final_first=str(cal.min().date()),final_last=str(cal.max().date()),
        industry_missing=int(inds.isna().sum().sum()),factor_missing=int(fac.isna().sum().sum()),bond_tail_missing=int(ret.isna().sum()),bond_2020_2025_missing=int(oldret.isna().sum()),
        numerical_fields_finite=bool(np.isfinite(inds).all().all() and np.isfinite(fac).all().all() and np.isfinite(ret).all() and np.isfinite(oldret).all()),
        adjusted_price_positive=bool((price.adjusted_close.dropna()>0).all()),split_events=len(events.get('splits',{})),macro={})
    daily=pd.read_parquet(OUT/'final_hmm/daily_risky_training.parquet')
    prefix=pd.read_parquet(ROOT/'outputs/foundation_revision_20261024/data/C2004/daily_risky.parquet')
    checks['sealed_daily_prefix_exact']=bool(np.array_equal(prefix.to_numpy(),daily.loc[prefix.index].to_numpy()))
    for label in ('X','B'):
        new=pd.read_parquet(OUT/f'final_hmm/raw_weekly_{label}.parquet');oldf=pd.read_parquet(ROOT/f'outputs/foundation_revision_20261024/data/C2004/weekly_{label}.parquet')
        checks[f'raw_{label}_prefix_exact']=bool(np.array_equal(new.loc[oldf.index.intersection(new.index)].to_numpy(),oldf.loc[new.index.intersection(oldf.index)].to_numpy()))
    for sid in ('VIXCLS','BAA10Y','T10Y2Y'):
        a=fred(ROOT/f'outputs/final_paper_evaluation/raw/{sid}_FRED.csv',sid);b=fred(OUT/f'sources/{sid}.csv',sid)
        old_ids=a.loc['2024-01-01':'2025-12-31'].dropna().index
        agreement=bool(b.reindex(old_ids).notna().all() and np.max(abs(a.loc[old_ids]-b.loc[old_ids]))<=1e-12)
        combined=pd.concat([a.loc[:'2025-12-31'],b.loc['2026-01-01':'2026-06-30']]).reindex(sessions('2019-12-01','2026-06-30'))
        available=combined.ffill().shift(1).reindex(cal)
        checks['macro'][sid]=dict(all_old_nonmissing_overlap_retained=agreement,missing_after_lag=int(available.isna().sum()),
            first_value_source='latest observed prior market session; reconstructed one-session lag',first_publication_vintage_verified=False)
    checks['passed']=bool(checks['numerical_fields_finite'] and checks['sealed_daily_prefix_exact'] and checks['raw_X_prefix_exact'] and checks['raw_B_prefix_exact']
        and checks['split_events']==0 and all(v['all_old_nonmissing_overlap_retained'] and v['missing_after_lag']==0 for v in checks['macro'].values()))
    save(OUT/'sources/ENDPOINT_NUMERICAL_COVERAGE.json',checks)
    if not checks['passed']:raise ValueError('Source/coverage identity gate failed; see saved evidence')
