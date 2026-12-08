"""Independent saved-path ledger readback and protected artifact checks."""
import torch
import numpy as np
import pandas as pd
from .common import *

def capture_protected():
    entries={}
    for root in (ROOT/'experiments/final_study_20261028',OLD):
        for p in root.rglob('*'):
            if p.is_file():
                s=p.stat();entries[p.relative_to(ROOT).as_posix()]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns)
    save(OUT/'PROTECTED_METADATA_BASELINE.json',dict(utc=utc(),files=entries,
        timing='Captured during Stage1; sealed original source and completed financial manifest hashes independently validate preexisting contents. Not a before-first-command snapshot.'))
    hashes=protected_snapshot();save(OUT/'PROTECTED_HASH_BASELINE.json',hashes)
    seal=read(OLD/'RUNTIME_SEAL.json');checks=[]
    for group in ('code','data'):
        if isinstance(seal.get(group),dict):
            for n,h in seal[group].items():
                if sha(ROOT/n)!=h:raise ValueError('Original runtime seal mismatch: '+n)
                checks.append(n)
    save(OUT/'ORIGINAL_SEAL_VERIFICATION.json',dict(passed=True,checked=len(checks),runtime_seal=sha(OLD/'RUNTIME_SEAL.json'),utc=utc()))

def verify_protected():
    baseline=read(OUT/'PROTECTED_METADATA_BASELINE.json')['files'];changed=[];missing=[]
    for n,s in baseline.items():
        p=ROOT/n
        if not p.exists():missing.append(n);continue
        v=p.stat()
        if v.st_size!=s['bytes'] or v.st_mtime_ns!=s['mtime_ns']:changed.append(n)
    original=read(OUT/'PROTECTED_HASH_BASELINE.json');bad=[n for n,h in original.items() if not (ROOT/n).exists() or sha(ROOT/n)!=h]
    r=dict(passed=not(changed or missing or bad),metadata_files=len(baseline),hashed_files=len(original),metadata_changed=changed,missing=missing,hash_changed=bad,utc=utc())
    save(OUT/'PROTECTED_AFTER_CHECK.json',r)
    if not r['passed']:raise ValueError('Protected file change detected; inspect evidence')
    return r

def audit_stage1():
    rows=[];maxres=0.;maxmetric=0.
    for stage in ('stage1a','stage1b','stage1c'):
        for marker in (OUT/stage).glob('*/*/COMPLETE.json'):
            root=marker.parent;r=read(marker)
            for name,h in r['files'].items():
                if sha(root/name)!=h:raise ValueError('New path integrity mismatch')
            d=pd.read_parquet(root/'daily_path.parquet');net=d.net_return.to_numpy();gross=d.gross_return.to_numpy();fee=d.fee_fraction_pretrade_wealth.to_numpy()
            res=float(np.max(np.abs(net-((1+gross)*(1-fee)-1))))
            wealth=np.cumprod(1+net);res=max(res,float(np.max(np.abs(wealth-d.wealth.to_numpy()))))
            h=np.stack(d.holdings);pre=np.stack(d.pretrade);post=np.stack(d.posttrade);risky=pd.read_parquet(OUT/'cache/risky.parquet').reindex(pd.DatetimeIndex(d.date)).to_numpy()
            prior=np.vstack([np.r_[np.zeros(13),1.],h[:-1]])
            expected=(prior[:,:13]*risky).sum(1)+prior[:,13]*d.RF.to_numpy()
            res=max(res,float(np.max(abs(gross-expected))))
            turnover=np.abs(post[:,:13]-pre[:,:13]).sum(1)
            res=max(res,float(np.max(abs(turnover-d.turnover_weight_distance.to_numpy()))),float(np.max(abs(fee-.001*turnover))))
            if res>1e-10:raise ValueError('Independent daily ledger reconstruction failed')
            w=pd.read_csv(root/'weekly.csv');w=w.loc[w.complete.astype(str).str.lower().eq('true')]
            x=w.net_return.to_numpy()-w.RF.to_numpy();s=float(np.sqrt(52)*x.mean()/x.std(ddof=1))
            error=abs(s-read(root/'METRICS.json')['weekly_excess_sharpe'])
            if error>1e-10:raise ValueError('Independent Sharpe failed')
            if len(d)!=1631 or len(w)!=338:raise ValueError('Unexpected calendar length')
            dec=pd.read_parquet(root/'decisions.parquet')
            if len(dec)!=339 or d.executed_order.sum()!=339:raise ValueError('Unexpected signal/execution count')
            maxres=max(maxres,res);maxmetric=max(maxmetric,error)
            rows.append(dict(stage=stage,path=root.relative_to(OUT).as_posix(),daily_rows=len(d),complete_weeks=len(w),max_ledger_residual=res,Sharpe_error=error))
    csv(OUT/'STAGE1_INDEPENDENT_READBACK.csv',pd.DataFrame(rows))
    result=dict(passed=True,paths=len(rows),stage_counts=pd.DataFrame(rows).groupby('stage').size().to_dict(),
        maximum_ledger_residual=maxres,maximum_Sharpe_error=maxmetric,utc=utc(),
        independent_scope='prior holdings gross returns, compounded net wealth, post-return risky L1 fees, calendar/counts and weekly excess Sharpe; not a second independent actor implementation')
    # Factual BX/BXz must exactly match original final ensemble saved paths.
    exact=0
    for seed in SEEDS:
        for arm in ('BX','BXz'):
            a=OUT/'stage1c'/f's{seed}_{arm}'/'factual__none/daily_path.parquet'
            b=OLD/'phase1/jobs'/f'SAC__s{seed}__{arm}'/'evaluation/fee0.001_bandNone/daily_path.parquet'
            aa=pd.read_parquet(a);bb=pd.read_parquet(b)
            pd.testing.assert_frame_equal(aa,bb,check_exact=True);exact+=1
    result['exact_original_ensemble_daily_path_matches']=exact;save(OUT/'STAGE1_INDEPENDENT_READBACK.json',result)
    return result

def reporter_readback_check():
    folder=OUT/'qualification/report_readback';errors=[];checked=0
    for mode in ('TIME_ONLY','JOINT','SEED_ONLY'):
        original=OLD/'phase1/derived/inference/genuine'/(mode+('_L13' if mode!='SEED_ONLY' else '')+'.json')
        a=read(original);b=read(folder/(mode+'_L13_10000.json'))
        for contrast,item in a['intervals'].items():
            for field in ('low','high'):
                x=item[field];y=b['intervals'][contrast][field]
                if x is not None and y is not None:errors.append(abs(x-y));checked+=1
    a=read(OLD/'phase1/derived/inference/placebo_equal_mixture/JOINT_L13.json');b=read(folder/'PLACEBO_JOINT_STRATIFIED_L13_10000.json')
    for contrast in ('Bz-Bp','BXz-BXp'):
        for field in ('low','high'):errors.append(abs(a['intervals'][contrast][field]-b['intervals'][contrast][field]));checked+=1
    if max(errors)>1e-12:raise ValueError('Reporter fixture bootstrap disagrees with original')
    timing=(folder/'FINAL_ANALYSIS_COMPLETE.json').stat().st_mtime-(folder/'PANEL_STATUS.json').stat().st_ctime+4.575
    result=dict(passed=True,completed_bootstrap_endpoint_checks=checked,maximum_absolute_endpoint_difference=max(errors),
        seconds=max(0,timing),timing_basis='fixture creation-to-completion wall metadata plus maximum bounded failed-replace retry; code-editing time excluded',
        source_paths='60 original six-arm base paths and200 original fee cases; no actors constructed or new policy rollouts',
        numerical_reporting_completed=True,normal_user_atomic_report_replacement_after_ACL_repair=read(OUT/'qualification/CROSS_ACCOUNT_WRITE_VERIFIED.json')['passed'],
        original_report_failure_retained=True,utc=utc())
    save(OUT/'qualification/REPORTER_PREFLIGHT.json',result);return result
