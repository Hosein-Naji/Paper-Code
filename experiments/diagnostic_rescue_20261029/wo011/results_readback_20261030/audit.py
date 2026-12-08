import datetime as dt
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from experiments.diagnostic_rescue_20261029.wo011.common import *
from experiments.diagnostic_rescue_20261029.wo011.campaign import status,tier_scores
from experiments.final_study_20261028.calendar_metrics import sessions
from experiments.final_study_20261028.inference import indices,sharpe_axis

DEST=OUT/'wo011_results_handoff_20261030'
FINAL=OUT/'final_rescue_package'
TZ=dt.timezone(dt.timedelta(hours=3,minutes=30))
def local(x):
    x=dt.datetime.fromtimestamp(x,dt.timezone.utc) if isinstance(x,(float,int)) else dt.datetime.fromisoformat(x)
    return x.astimezone(TZ).strftime('%Y-%m-%d %H:%M:%S Tehran')

def recompute(d,w,fee_rate,risky,factors,calendar):
    dates=pd.DatetimeIndex(d.date);h=np.stack(d.holdings);previous=np.vstack([np.r_[np.zeros(13),1.],h[:-1]])
    rf=factors.loc[dates,'risk_free_return'].to_numpy();np.testing.assert_array_equal(d.RF.to_numpy(),rf)
    gross=(previous[:,:13]*risky.loc[dates].to_numpy()).sum(1)+previous[:,13]*rf
    pre=np.stack(d.pretrade);post=np.stack(d.posttrade);turn=np.abs(post[:,:13]-pre[:,:13]).sum(1);fee=turn*fee_rate
    net=(1+gross)*(1-fee)-1;wealth=np.cumprod(1+net)
    residual=max(float(abs(gross-d.gross_return.to_numpy()).max()),float(abs(net-d.net_return.to_numpy()).max()),float(abs(wealth-d.wealth.to_numpy()).max()),
        float(abs(turn-d.turnover_weight_distance.to_numpy()).max()),float(abs(fee-d.fee_fraction_pretrade_wealth.to_numpy()).max()),float(abs(post-h).max()),float(abs(h.sum(1)-1).max()))
    iso=dates.isocalendar();keys=iso.year.to_numpy()*100+iso.week.to_numpy();starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
    ends=np.r_[starts[1:],len(dates)];weekly_net=np.multiply.reduceat(1+d.net_return.to_numpy(),starts)-1;weekly_rf=np.multiply.reduceat(1+rf,starts)-1
    ci=calendar.isocalendar();ck=ci.year.to_numpy()*100+ci.week.to_numpy();flags=[]
    for st,en in zip(starts,ends):flags.append(dates[st:en].equals(calendar[ck==keys[st]]))
    flags=np.asarray(flags);np.testing.assert_array_equal(w.complete.to_numpy(bool),flags)
    np.testing.assert_array_equal(w.year.to_numpy(),iso.year.to_numpy()[starts]);np.testing.assert_array_equal(w.week.to_numpy(),iso.week.to_numpy()[starts])
    np.testing.assert_allclose(w.net_return,weekly_net,atol=1e-14,rtol=0);np.testing.assert_allclose(w.RF,weekly_rf,atol=1e-14,rtol=0)
    x=weekly_net[flags]-weekly_rf[flags];r=weekly_net[flags];sd=x.std(ddof=1);e=h[:,:13].sum(1);shape=np.divide(h[:,:13],e[:,None],out=np.zeros_like(h[:,:13]),where=e[:,None]>1e-12)
    yrs=((dates[-1]-dates[0]).days+1)/365.25;draw=wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1;down=np.sqrt(np.mean(np.minimum(x,0)**2));var=-np.quantile(r,.05,method='linear');tail=r[r<=-var];cagr=wealth[-1]**(1/yrs)-1
    m=dict(weekly_excess_sharpe=np.sqrt(52)*x.mean()/sd,weekly_excess_vol=sd*np.sqrt(52),net_total_return=wealth[-1]-1,CAGR=cagr,max_daily_drawdown=draw.min(),
        weekly_excess_Sortino=np.sqrt(52)*x.mean()/down if down>1e-12 else None,Calmar=cagr/abs(draw.min()) if draw.min()<-1e-12 else None,
        weekly_net_VaR05_loss=var,weekly_net_ES05_loss=-tail.mean(),mean_exposure=e.mean(),mean_cash=h[:,-1].mean(),mean_Treasury=h[:,12].mean(),
        risky_HHI=np.mean((shape[e>1e-12]**2).sum(1)),whole_HHI=np.mean((h*h).sum(1)),turnover=turn.sum(),fee_fractions=fee.sum(),fee_dollars=d.fee_dollars.sum())
    return m,residual,weekly_net[flags],weekly_rf[flags]

def run():
    DEST.mkdir(exist_ok=True);verify();save(DEST/'STOP_VERIFICATION.json',status(True))
    source_files={};jobs=[];physical=[];records={};cases=[];max_res=0.;max_error=0.;metric_errors={};risky=pd.read_parquet(OUT/'cache/risky.parquet');factors=pd.read_parquet(OUT/'cache/factors.parquet')
    calendar=sessions('2019-12-23','2026-07-10');promotion=read(RUN/'PROMOTION.json');selected=promotion['selected'];selected_policy=tuple(map(int,selected['policy'].split('_')))
    alljobs=[job(d,s,a) for d in DESIGNS for s in (11,23,47) for a in ARMS[:4]]
    alljobs += [job(selected['design'],s,a) for s in (59,71) for a in ARMS[:4]]+[job(selected['design'],s,a) for s in FIVE for a in ('Bp','BXp')]
    def keep(p):source_files[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in RUN.glob('*.json'):
        if p.name not in ('DELIVERY.json','HANDOFF_MANIFEST.json'):keep(p)
    for p in FINAL.glob('*'):
        if p.is_file():keep(p)
    for j in alljobs:
        src=source(j);tc=read(src/'TRAINING_COMPLETE.json');assert tc['cycles']==30000 and tc['transitions']==35000 and tc['optimizer_steps']==90000
        for n,h in tc['files'].items():
            if sha(src/n)!=h:raise ValueError('Completed actor artifact differs')
            keep(src/n)
        for n in ('IDENTITY.json','JOB_STATUS.json','TRAINING_COMPLETE.json','WO011_WORK.json','INHERITED.json','LATEST.json','terminal.log'):
            if (src/n).exists():keep(src/n)
        identity=read(src/'IDENTITY.json');new=(src.is_relative_to(RUN));device=identity['config']['device']
        jobs.append(dict(**j,source=src.relative_to(ROOT).as_posix(),new_or_continued=new,inherited=(src/'INHERITED.json').exists(),device=device,cycles=tc['cycles'],transitions=tc['transitions'],optimizer_steps=tc['optimizer_steps']))
        if (src/'WO011_WORK.json').exists():
            for r in read(src/'WO011_WORK.json')['sessions']:physical.append(dict(job=j['job_id'],device=device,**r))
        for marker in (src/'evaluation').glob('*/COMPLETE.json'):
            p=marker.parent;records[p]=dict(kind='policy',design=j['design'],seed=j['seed'],arm=j['arm'],policy=p.name,fee=.001)
    for marker in (FINAL/'fee_paths').glob('*/COMPLETE.json'):
        p=marker.parent;r=read(marker)['identity'];records[p]=dict(kind='fee',design=selected['design'],seed=r['seed'],arm=r['arm'],policy=selected['policy'],fee=r['fee'])
    phasea=pd.read_csv(RUN/'phase_a/ALL_270_LEVELS.csv')
    for r in phasea.itertuples():records[ROOT/r.path]=dict(kind='PhaseA',design='WO009_frozen',seed=r.seed,arm=r.arm,policy=r.policy,mask=r.mask,fee=.001)
    check_rows=[];weekly_arrays={};frame_daily={}
    for i,(p,meta) in enumerate(records.items()):
        marker=complete(p);keep(p/'COMPLETE.json')
        for n in marker['files']:keep(p/n)
        d=pd.read_parquet(p/'daily_path.parquet');w=pd.read_csv(p/'weekly.csv');stored=read(p/'METRICS.json')
        if len(d)!=1631 or int(w.complete.sum())!=338:raise ValueError('Evaluation calendar mismatch')
        m,res,r,rf=recompute(d,w,meta['fee'],risky,factors,calendar);max_res=max(max_res,res);err=0.
        for key,value in m.items():
            if value is not None and stored.get(key) is not None:
                e=abs(float(value)-float(stored[key]));err=max(err,e);metric_errors[key]=max(metric_errors.get(key,0.),e)
        if err>1e-10 or res>1e-10:raise ValueError('Independent path reconstruction failed')
        max_error=max(max_error,err);cases.append(dict(**meta,path=p.relative_to(ROOT).as_posix(),**m));check_rows.append(dict(path=p.relative_to(ROOT).as_posix(),kind=meta['kind'],metric_error=err,ledger_error=res))
        if meta['kind']=='policy' and meta['design']==selected['design'] and meta['policy']==selected['policy']:
            weekly_arrays[(meta['seed'],meta['arm'])]=(r,rf);frame_daily[(meta['seed'],meta['arm'])]=d
        if i%100==99:print('Verified',i+1,'/',len(records),'financial paths',flush=True)
    frame=pd.DataFrame(cases);jobframe=pd.DataFrame(jobs);work=pd.DataFrame(physical)
    csv(DEST/'ALL_VERIFIED_FINANCIAL_PATH_METRICS.csv',frame);csv(DEST/'PATH_READBACK_CHECKS.csv',pd.DataFrame(check_rows));csv(DEST/'ALL_54_TRAINING_JOBS.csv',jobframe);csv(DEST/'WO011_PHYSICAL_WORK_SESSIONS.csv',work)
    screen=pd.read_csv(RUN/'ALL_SCREEN_LEVELS.csv');assert len(screen)==288
    ranked,best=tier_scores(screen,read(RUN/'DESIGN.json')['fallback'])
    def same(a,b):
        for key,value in a.items():
            if isinstance(value,(float,np.floating)):
                if abs(value-b[key])>1e-12:raise ValueError('Promotion numeric field differs: '+key)
            elif clean(value)!=b[key]:raise ValueError('Promotion field differs: '+key)
    same(best,selected)
    for a,b in zip(ranked,promotion['candidates']):
        same(a,b)
    csv(DEST/'REPRODUCED_ALL_24_RANKINGS.csv',pd.DataFrame(ranked))
    final=pd.read_csv(FINAL/'SELECTED_ALL_AVAILABLE_SEED_METRICS.csv');assert len(final)==30
    computed=frame.loc[(frame.kind=='policy')&(frame.design==selected['design'])&(frame.policy==selected['policy'])]
    assert len(computed)==30
    for r in computed.itertuples():
        q=final.loc[(final.seed==r.seed)&(final.arm==r.arm)].iloc[0]
        if abs(q.weekly_excess_sharpe-r.weekly_excess_sharpe)>1e-12:raise ValueError('Final aggregate disagreement')
    # Complete before/after selection means and new-pair-only extension.
    v=computed.pivot(index='seed',columns='arm',values='weekly_excess_sharpe').loc[list(FIVE)];effects_rows=[]
    for label,seeds in [('selection_3',(11,23,47)),('additional_2',(59,71)),('all_5',FIVE)]:
        q=v.loc[list(seeds)]
        for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX'),('Bz','Bp'),('BXz','BXp')]:
            delta=q[a]-q[b];effects_rows.append(dict(panel=label,contrast=a+'-'+b,n=len(q),left_mean=q[a].mean(),right_mean=q[b].mean(),effect=delta.mean(),SD=delta.std(ddof=1),positive=int((delta>0).sum()),negative=int((delta<0).sum())))
    csv(DEST/'SELECTION_ADDITIONAL_AND_FIVE_SEED_EFFECTS.csv',pd.DataFrame(effects_rows))
    old_rows=[]
    for seed in FIVE:
        for arm in ARMS:
            p=OLD/'phase1/jobs'/f'SAC__s{seed}__{arm}'/'evaluation/fee0.001_bandNone';complete(p);m=read(p/'METRICS.json');old_rows.append(dict(seed=seed,arm=arm,**m))
    old=pd.DataFrame(old_rows);csv(DEST/'SAME_FIVE_SEED_WO009_ORIGINAL_LEVELS.csv',old)
    comp=[]
    for arm in ARMS:
        before=old.loc[old.arm==arm].set_index('seed');after=computed.loc[computed.arm==arm].set_index('seed')
        for seed in FIVE:comp.append(dict(seed=seed,arm=arm,old_WO009_Sharpe=before.loc[seed,'weekly_excess_sharpe'],new_D1_Sharpe=after.loc[seed,'weekly_excess_sharpe'],difference=after.loc[seed,'weekly_excess_sharpe']-before.loc[seed,'weekly_excess_sharpe']))
    csv(DEST/'MATCHED_SEED_PACKAGE_COMPARISON.csv',pd.DataFrame(comp))
    # Independently aggregate behavior and annual/LOYO summaries already saved.
    behavior=pd.read_csv(FINAL/'CONDITIONAL_BEHAVIOR.csv');csv(DEST/'CONDITIONAL_ACROSS_SEED_MEANS.csv',behavior.groupby(['arm','scheme','group','stage']).mean(numeric_only=True).drop(columns=['seed']).reset_index())
    assoc=pd.read_csv(FINAL/'SCORE_EXPOSURE_ASSOCIATIONS.csv');csv(DEST/'SCORE_EXPOSURE_ASSOCIATION_MEANS.csv',assoc.groupby(['arm','stage']).mean(numeric_only=True).drop(columns=['seed']).reset_index())
    ann=pd.read_csv(FINAL/'ANNUAL_RESULTS.csv');csv(DEST/'ANNUAL_MEAN_RETURNS_EXPOSURES.csv',ann.groupby(['arm','year']).mean(numeric_only=True).drop(columns=['seed']).reset_index())
    benchmark=pd.read_csv(FINAL/'FROZEN_REFERENCE_LEVELS.csv').set_index('name');beat=[]
    for arm in ARMS:
        q=computed.loc[computed.arm==arm]
        for ref in benchmark.index:
            val=benchmark.loc[ref,'weekly_excess_sharpe']
            if pd.isna(val):continue
            beat.append(dict(arm=arm,reference=ref,reference_Sharpe=val,mean_difference=q.weekly_excess_sharpe.mean()-val,positive_seeds=int((q.weekly_excess_sharpe>val).sum()),n=5))
    csv(DEST/'ALL_BENCHMARK_SHARPE_GAPS.csv',pd.DataFrame(beat))
    tele=[]
    for p in [RUN/'pool_telemetry.jsonl']+list((RUN/'jobs').glob('*/telemetry.jsonl')):
        keep(p)
        for line in p.read_text(encoding='utf8').splitlines():r=__import__('json').loads(line);r['stream']='pool' if p.parent==RUN else p.parent.name;tele.append(r)
    t=pd.DataFrame(tele);t['pressure']=(t.memory_percent>=88)|(t.host_available<=1_800_000_000)|(t.gpu_temperature>=80)
    summary=t.groupby('stream').agg(samples=('utc','size'),pressure_samples=('pressure','sum'),peak_memory_percent=('memory_percent','max'),minimum_available_bytes=('host_available','min'),peak_gpu_temperature=('gpu_temperature','max')).reset_index();csv(DEST/'RESOURCE_SUMMARY.csv',summary)
    state=read(RUN/'STATUS.json');budget=read(RUN/'BUDGET.json');start=dt.datetime.fromisoformat(budget['start_utc']).timestamp();stop=dt.datetime.fromisoformat(state['utc']).timestamp()
    timing=dict(start_Tehran=local(budget['start_utc']),end_Tehran=local(state['utc']),promotion_Tehran=local((RUN/'PROMOTION.json').stat().st_mtime),
        overall_deadline_Tehran=local(budget['deadline_epoch']),training_boundary_Tehran=local(budget['training_deadline_epoch']),elapsed_seconds=stop-start,unused_global_seconds=budget['deadline_epoch']-stop,
        new_interactions=int(work.transitions.sum()),new_optimizer_steps=int(work.optimizer_steps.sum()),new_cycles=int(work.optimizer_steps.sum())//3,worker_sessions=len(work),worker_session_seconds=float(work.seconds.sum()))
    assert timing['new_interactions']==1317931 and timing['new_optimizer_steps']==3398793 and timing['new_cycles']==1132931
    save(DEST/'TIMING_AND_WORK_ACCOUNTING.json',timing)
    protected=read(OUT/'PROTECTED_HASH_BASELINE.json');bad=[n for n,h in protected.items() if sha(ROOT/n)!=h]
    if bad:raise ValueError('Original WO009 changed')
    old_sources=read(OUT/'results_handoff_20261030/SOURCE_HASHES.json');prior_changed=[n for n,h in old_sources.items() if sha(ROOT/n)!=h]
    if prior_changed:raise ValueError('WO010 prior report source changed')
    result=dict(passed=True,financial_paths=len(records),path_kinds=frame.groupby('kind').size().to_dict(),trained_models=len(jobframe),new_or_continued_jobs=int(jobframe.new_or_continued.sum()),
        metric_error=max_error,metric_errors=metric_errors,ledger_error=max_res,all_path_daily_rows=1631,all_path_complete_weeks=338,all_seeds_present=True,
        promotion_reproduced=True,fallback_used=selected['tier']==4,protected_WO009_hashes=len(protected),prior_WO010_source_hashes_unchanged=len(old_sources),
        all_budget_work_complete=True,no_new_training_or_fitting_or_actor_evaluation=True,utc=utc())
    save(DEST/'VERIFICATION.json',result);save(DEST/'SOURCE_HASHES.json',source_files)
    # Store compact base arrays for independent inference readback, not actors.
    np.savez(DEST/'SELECTED_COMPLETE_WEEK_ARRAYS.npz',RF=weekly_arrays[(11,'B')][1],**{arm:np.stack([weekly_arrays[(s,arm)][0] for s in FIVE]) for arm in ARMS})
    print(__import__('json').dumps(dict(verification=result,timing=timing),indent=2))

if __name__=='__main__':run()
