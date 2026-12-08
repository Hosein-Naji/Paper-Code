"""WO010 reporting only: no learner, HMM fitting, or actor financial rollout."""
import argparse
import datetime as dt
from pathlib import Path
import re
import shutil
import zipfile
import torch
import numpy as np
import pandas as pd
from experiments.diagnostic_rescue_20261029.common import ROOT,OUT,OLD,ARMS,SEEDS,POLICIES,POINTS,read,save,csv,sha,utc,verify_release
from experiments.diagnostic_rescue_20261029.campaign import status
from experiments.final_study_20261028.calendar_metrics import weekly,metrics,sharpe

DEST=OUT/'results_handoff_20261030'
TZ=dt.timezone(dt.timedelta(hours=3,minutes=30))

def local(value):
    x=dt.datetime.fromtimestamp(value,dt.timezone.utc) if isinstance(value,(float,int)) else dt.datetime.fromisoformat(value)
    return x.astimezone(TZ).strftime('%Y-%m-%d %H:%M:%S Tehran (UTC+03:30)')

def md(frame,columns=None):
    if columns is not None:frame=frame.loc[:,columns]
    return frame.to_markdown(index=False,floatfmt='.6f') if len(frame) else '_No completed evidence._'

def main():
    DEST.mkdir(parents=True,exist_ok=True);release=verify_release();stopcheck=status(verify=True);save(DEST/'STOP_AND_RECOVERY_VERIFICATION.json',stopcheck)
    budget=read(OUT/'CAMPAIGN_BUDGET.json');saved_status=read(OUT/'CAMPAIGN_STATUS.json')
    source_hashes={};jobs=[];physical=[];paths=[];annual=[];loyo=[];associations=[];max_metric_error=0.;max_ledger_error=0.;markers=0
    risky=pd.read_parquet(OUT/'cache/risky.parquet');market=pd.read_parquet(OUT/'cache/signals.parquet');arrays=np.load(OUT/'cache/arrays.npz')
    sig=pd.DatetimeIndex(market.signal);actual_p=arrays['p_high'];expected_weeks=None;expected_rf=None
    def retain(path):source_hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    for p in (OUT/'CAMPAIGN_STATUS.json',OUT/'CAMPAIGN_BUDGET.json',OUT/'PREPARATION_RELEASE.json',OUT/'STAGE2_ALL_CANDIDATE_LEVELS.csv',OUT/'pool_telemetry.jsonl'):retain(p)
    jobpaths={}
    for design in ('D1','D3'):
        for seed in (11,23,47):
            for arm in ARMS[:4]:
                name=f'{design}__s{seed}__{arm}';folder=OUT/'jobs'/name;jobpaths[name]=folder
                state=read(folder/'JOB_STATUS.json') if (folder/'JOB_STATUS.json').exists() else dict(status='NOT_STARTED',cycles=0,transitions=0,optimizer_steps=0)
                for n in ('JOB_STATUS.json','IDENTITY.json','WORK.json','TRAINING_COMPLETE.json','LATEST.json','terminal.log'):
                    if (folder/n).exists():retain(folder/n)
                for f in folder.glob('actor_*.pt'):retain(f)
                complete=(folder/'TRAINING_COMPLETE.json').exists();archives=[int(f.stem.split('_')[1]) for f in folder.glob('actor_*.pt')]
                if complete:
                    for n,h in read(folder/'TRAINING_COMPLETE.json')['files'].items():
                        if sha(folder/n)!=h:raise ValueError('Completed actor hash differs')
                    markers+=1
                evaluations=list((folder/'evaluation').glob('*/COMPLETE.json')) if folder.exists() else []
                jobs.append(dict(job=name,design=design,seed=seed,arm=arm,status=state['status'],cycles=state['cycles'],transitions=state['transitions'],optimizer_steps=state['optimizer_steps'],
                    training_complete=complete,evaluated_policies=len(evaluations),archived_points=','.join(map(str,sorted(archives)))))
                if (folder/'WORK.json').exists():
                    for row in read(folder/'WORK.json')['sessions']:physical.append(dict(job=name,design=design,**row))
                for marker in evaluations:
                    retain(marker);meta=read(marker);base=marker.parent
                    for n,h in meta['files'].items():
                        if sha(base/n)!=h:raise ValueError('Financial artifact hash differs')
                        retain(base/n)
                    markers+=1
                    d=pd.read_parquet(base/'daily_path.parquet');w=pd.read_csv(base/'weekly.csv');w=w.loc[w.complete.astype(str).str.lower().eq('true')].reset_index(drop=True)
                    if len(d)!=1631 or len(w)!=338:raise ValueError('Unexpected evaluation calendar')
                    wk=w[['year','week']].to_numpy();rf=w.RF.to_numpy()
                    if expected_weeks is None:expected_weeks=wk;expected_rf=rf
                    else:np.testing.assert_array_equal(wk,expected_weeks);np.testing.assert_array_equal(rf,expected_rf)
                    computed=metrics(d,weekly(d));stored=read(base/'METRICS.json')
                    for k,v in computed.items():
                        if isinstance(v,float) and stored.get(k) is not None:max_metric_error=max(max_metric_error,abs(v-stored[k]))
                    h=np.stack(d.holdings);previous=np.vstack([np.r_[np.zeros(13),1.],h[:-1]])
                    gross=(previous[:,:13]*risky.loc[pd.DatetimeIndex(d.date)].to_numpy()).sum(1)+previous[:,13]*d.RF.to_numpy()
                    pre=np.stack(d.pretrade);post=np.stack(d.posttrade);turn=np.abs(post[:,:13]-pre[:,:13]).sum(1)
                    fee=.001*turn;net=(1+gross)*(1-fee)-1
                    residual=max(float(abs(gross-d.gross_return.to_numpy()).max()),float(abs(net-d.net_return.to_numpy()).max()),
                        float(abs(np.cumprod(1+net)-d.wealth.to_numpy()).max()),float(abs(turn-d.turnover_weight_distance.to_numpy()).max()))
                    max_ledger_error=max(max_ledger_error,residual)
                    if residual>1e-10 or max_metric_error>1e-10:raise ValueError('Independent accounting/metrics check failed')
                    policy=base.name;paths.append(dict(design=design,seed=seed,arm=arm,policy=policy,path=base.relative_to(ROOT).as_posix(),**computed))
                    for year,g in d.groupby(pd.DatetimeIndex(d.date).year):
                        ww=weekly(g);ex=ww.loc[ww.complete,'excess_return'];hh=np.stack(g.holdings)
                        annual.append(dict(design=design,seed=seed,arm=arm,policy=policy,year=year,net_return=float(np.prod(1+g.net_return)-1),weekly_excess_sharpe=sharpe(ex),
                            mean_exposure=float(hh[:,:13].sum(1).mean()),complete_weeks=len(ex),daily_rows=len(g)))
                    for year in range(2020,2027):
                        ex=(w.net_return-w.RF).to_numpy()[w.year.to_numpy()!=year]
                        loyo.append(dict(design=design,seed=seed,arm=arm,policy=policy,excluded_iso_year=year,weekly_excess_sharpe=sharpe(ex),weeks=len(ex)))
                    dec=pd.read_parquet(base/'decisions.parquet');ix=sig.get_indexer(pd.DatetimeIndex(dec.signal));p=actual_p[ix]
                    target=np.stack(dec.proposed_effective_target);e=target[:,:13].sum(1)
                    for high in (False,True):
                        m=(p>.5)==high
                        associations.append(dict(design=design,seed=seed,arm=arm,policy=policy,high_risk_state=high,signals=int(m.sum()),
                            proposed_exposure=float(e[m].mean()),proposed_Treasury=float(target[m,12].mean()),Pearson_p_exposure=float(np.corrcoef(p,e)[0,1])))
    jobframe=pd.DataFrame(jobs);work=pd.DataFrame(physical);levels=pd.DataFrame(paths);ann=pd.DataFrame(annual);lo=pd.DataFrame(loyo)
    for n,f in [('JOB_COMPLETION_INVENTORY.csv',jobframe),('PHYSICAL_WORK_SESSIONS.csv',work),('ALL_120_VERIFIED_PATHS.csv',levels),('ANNUAL_ALL_SAVED_PATHS.csv',ann),('LOYO_ALL_SAVED_PATHS.csv',lo),('CONDITIONAL_PROPOSED_HOLDINGS.csv',pd.DataFrame(associations))]:csv(DEST/n,f)
    published=pd.read_csv(OUT/'STAGE2_ALL_CANDIDATE_LEVELS.csv');cols=['design','seed','arm','policy'];left=published.sort_values(cols).reset_index(drop=True);right=levels.sort_values(cols).reset_index(drop=True)
    if len(left)!=len(right):raise ValueError('Aggregate path inventory differs')
    for key in cols:np.testing.assert_array_equal(left[key].astype(str),right[key].astype(str))
    np.testing.assert_allclose(left.weekly_excess_sharpe,right.weekly_excess_sharpe,atol=1e-12,rtol=0)
    paired=[];common=[];all_metrics=['weekly_excess_sharpe','CAGR','net_total_return','max_daily_drawdown','mean_exposure','mean_Treasury','turnover','fee_fractions']
    for (design,policy),g in levels.groupby(['design','policy']):
        v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
        for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX')]:
            good=v.loc[:,[a,b]].dropna();delta=good[a]-good[b]
            paired.append(dict(design=design,policy=policy,contrast=a+'-'+b,paired_seeds=','.join(map(str,good.index.tolist())),n=len(good),
                left_mean=good[a].mean(),right_mean=good[b].mean(),effect=delta.mean(),SD=delta.std(ddof=1) if len(good)>1 else None,positive=int((delta>0).sum()),negative=int((delta<0).sum())))
        good=v.dropna(subset=list(ARMS[:4]));record=dict(design=design,policy=policy,common_four_arm_seed_count=len(good),common_seeds=','.join(map(str,good.index.tolist())))
        record.update({a:good[a].mean() for a in ARMS[:4]})
        record.update(Bz_B=(good.Bz-good.B).mean(),BXz_BX=(good.BXz-good.BX).mean(),positive_Bz_B=int((good.Bz>good.B).sum()),positive_BXz_BX=int((good.BXz>good.BX).sum()))
        common.append(record)
    pairs=pd.DataFrame(paired);balanced=pd.DataFrame(common);csv(DEST/'ALL_MATCHED_PAIR_CONTRASTS.csv',pairs);csv(DEST/'COMMON_FOUR_ARM_PANELS.csv',balanced)
    metric_means=levels.groupby(['design','policy','arm']).agg(n=('seed','size'),**{k:(k,'mean') for k in all_metrics}).reset_index();csv(DEST/'ALL_AVAILABLE_ARM_MEANS_WITH_N.csv',metric_means)
    seed_detail=[]
    for (design,policy),g in levels.groupby(['design','policy']):
        v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
        for seed,row in v.iterrows():seed_detail.append(dict(design=design,policy=policy,seed=seed,**{a:row.get(a,np.nan) for a in ARMS[:4]},Bz_B=row.Bz-row.B,BXz_BX=row.BXz-row.BX))
    csv(DEST/'ALL_SEED_SHARPE_LEVELS_AND_EFFECTS.csv',pd.DataFrame(seed_detail))
    temporal=[]
    for name,f,col in [('annual',ann,'year'),('LOYO',lo,'excluded_iso_year')]:
        for (design,policy,year),g in f.groupby(['design','policy',col]):
            v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
            for a,b in [('Bz','B'),('BXz','BX')]:
                q=v[[a,b]].dropna();z=q[a]-q[b]
                temporal.append(dict(panel=name,design=design,policy=policy,year=year,contrast=a+'-'+b,n=len(q),paired_seeds=','.join(map(str,q.index)),mean=z.mean(),positive=int((z>0).sum())))
    temporal=pd.DataFrame(temporal);csv(DEST/'ANNUAL_AND_LOYO_PAIRED_EFFECTS.csv',temporal)
    telemetry=[]
    for file in [OUT/'pool_telemetry.jsonl']+list((OUT/'jobs').glob('*/telemetry.jsonl')):
        for line in file.read_text(encoding='utf8').splitlines():
            r=__import__('json').loads(line);r['stream']='pool' if file.parent==OUT else file.parent.name;telemetry.append(r)
        retain(file)
    tele=pd.DataFrame(telemetry);tele['over_memory_limit']=tele.host_used>=12_000_000_000;csv(DEST/'ALL_TELEMETRY.csv',tele)
    resource=tele.groupby('stream').agg(samples=('utc','size'),over_memory_samples=('over_memory_limit','sum'),max_host_used_bytes=('host_used','max'),max_gpu_temperature=('gpu_temperature','max')).reset_index();csv(DEST/'RESOURCE_SUMMARY.csv',resource)
    logical={k:int(jobframe[k].sum()) for k in ('cycles','transitions','optimizer_steps')};physical_totals={k:int(work[k].sum()) for k in ('transitions','optimizer_steps')}
    planned=dict(cycles=720000,transitions=840000,optimizer_steps=2160000);remaining={k:planned[k]-logical[k] for k in planned}
    elapsed=(dt.datetime.fromisoformat(saved_status['utc'])-dt.datetime.fromisoformat(budget['created_utc'])).total_seconds()
    timing=dict(start_utc=budget['created_utc'],stop_utc=saved_status['utc'],start_Tehran=local(budget['created_utc']),stop_Tehran=local(saved_status['utc']),
        local_stage2_deadline_Tehran=local(budget['stage2_deadline_epoch']),global_deadline_Tehran=local(budget['absolute_deadline_epoch']),
        elapsed_seconds=elapsed,seconds_to_global_deadline_at_stop=budget['absolute_deadline_epoch']-dt.datetime.fromisoformat(saved_status['utc']).timestamp(),
        effective_completed_cycles_per_elapsed_second=logical['cycles']/elapsed,physical_worker_session_seconds=float(work.seconds.sum()),benchmark_pool_rate=read(OUT/'benchmark/BENCHMARK.json')['measured_pool_cycles_per_second'])
    save(DEST/'TIMING_AND_WORK_ACCOUNTING.json',dict(logical=logical,physical=physical_totals,planned=planned,remaining=remaining,timing=timing))
    # Recheck protected contents without overwriting the earlier snapshot.
    protected=read(OUT/'PROTECTED_HASH_BASELINE.json');bad=[n for n,h in protected.items() if not (ROOT/n).exists() or sha(ROOT/n)!=h]
    if bad:raise ValueError('Original protected content differs')
    verification=dict(passed=True,paths_verified=len(levels),training_manifests_verified=int(jobframe.training_complete.sum()),completion_manifests_verified=markers,
        max_metric_error=max_metric_error,max_ledger_residual=max_ledger_error,all_paths_daily_rows=1631,all_paths_complete_weeks=338,
        aggregate_table_agrees=True,live_workers=stopcheck['live_workers'],partial_state_checksums_verified=True,logical_equals_physical=logical['transitions']==physical_totals['transitions'] and logical['optimizer_steps']==physical_totals['optimizer_steps'],
        protected_hashes_verified=len(protected),protected_hash_changes=bad,effective_runtime_release=sha(OUT/'PREPARATION_RELEASE.json'),
        no_new_training_fitting_or_actor_rollouts=True,no_new_bootstrap=True,utc=utc())
    save(DEST/'VERIFICATION.json',verification);save(DEST/'SOURCE_HASHES.json',source_hashes)
    figures(levels,pairs)
    write_report(jobframe,levels,metric_means,pairs,balanced,temporal,resource,timing,logical,remaining,verification)
    print(__import__('json').dumps(dict(verification=verification,logical=logical,remaining=remaining,timing=timing,common_panels=common[:2]),indent=2))

def figures(levels,pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,(design,group) in zip(axes,pairs.groupby('design')):
        for contrast,g in group.loc[~group.policy.str.contains('_') & group.contrast.isin(['Bz-B','BXz-BX'])].groupby('contrast'):
            g=g.assign(cycles=g.policy.astype(int)).sort_values('cycles');ax.plot(g.cycles,g.effect,marker='o',label=f'{contrast}; n={int(g.n.iloc[0])}')
        ax.axhline(0,color='black',linewidth=.7);ax.set_title(design+' — incomplete 3-seed screen');ax.set_xlabel('Learning cycles');ax.legend(fontsize=8)
    axes[0].set_ylabel('Mean paired weekly excess Sharpe difference');fig.tight_layout();fig.savefig(DEST/'PARTIAL_CHECKPOINT_EFFECTS.png',dpi=200);fig.savefig(DEST/'PARTIAL_CHECKPOINT_EFFECTS.pdf');plt.close(fig)

def write_report(jobs,levels,means,pairs,balanced,temporal,resources,timing,logical,remaining,verification):
    stage1=read(OUT/'STAGE1_INDEPENDENT_READBACK.json');smooth=read(OUT/'SMOOTH_REPRESENTATION_CHECK.json')
    blocks=pd.read_csv(OUT/'STAGE1C_QUANTIFIED_SENSITIVITY_SUMMARY.csv');year22=pd.read_csv(OUT/'STAGE1C_2022_INTERVENTION_SUMMARY.csv')
    s1a=pd.read_csv(OUT/'STAGE1A_CONTRASTS.csv');s1b=pd.read_csv(OUT/'STAGE1B_CONTRASTS.csv');jac=pd.read_csv(OUT/'STAGE1C_FEATURE_RANKING.csv')
    s1table=[]
    for policy,g in s1a.groupby('policy'):
        v=g.set_index('contrast');s1table.append(dict(policy=policy,Bz_B=v.loc['Bz-B','mean'],positive_Bz_B=int(v.loc['Bz-B','positive']),
            BXz_BX=v.loc['BXz-BX','mean'],positive_BXz_BX=int(v.loc['BXz-BX','positive'])))
    older=[]
    for (stage,recipe,policy),g in s1b.groupby(['stage','recipe','policy']):
        v=g.set_index('contrast');older.append(dict(source=stage,recipe=recipe,policy=policy,n=int(v.loc['Bz-B','paired_seeds']),Bz_B=v.loc['Bz-B','mean'],positive_Bz_B=int(v.loc['Bz-B','positive']),BXz_BX=v.loc['BXz-BX','mean'],positive_BXz_BX=int(v.loc['BXz-BX','positive'])))
    thirty=pairs.loc[pairs.policy=='30000'];d3=thirty.loc[(thirty.design=='D3')&(thirty.contrast=='Bz-B')].iloc[0];d1=thirty.loc[(thirty.design=='D1')&(thirty.contrast=='Bz-B')].iloc[0]
    economics=means.loc[means.policy.isin(['30000','20000_25000_30000'])].copy()
    for col in ('CAGR','net_total_return','max_daily_drawdown','mean_exposure'):economics[col]=100*economics[col]
    economics=economics.rename(columns={'CAGR':'CAGR_pct','net_total_return':'total_return_pct','max_daily_drawdown':'MaxDD_pct','mean_exposure':'exposure_pct'})
    completeness=jobs.groupby(['design','status']).size().reset_index(name='jobs');pool=resources.loc[resources.stream=='pool'].iloc[0]
    memory_fraction=100*pool.over_memory_samples/pool.samples;effective=timing['effective_completed_cycles_per_elapsed_second']
    texts=['# WO-010 results report: completed forensics and partial rescue screen','',
        'Prepared 30 October 2026 for analysis/critic review. This report supersedes the preparation snapshot as the description of the user-launched run. Canonical raw results and the sealed runner are preserved.','',
        '## 1. Main finding and actual completion status','',
        '**WO-010 has not completed its planned rescue search or multi-seed extension.** Stage 1 is complete. The user-launched Stage 2 stopped at its persisted two-hour local deadline with **15/24 training jobs complete, two partial jobs saved, and seven jobs not started**. It produced **120/192 planned checkpoint/ensemble financial paths**. No configuration was promoted and Stage 3 did not run. There is no new five- or ten-seed rescue result, placebo result, or rescue bootstrap interval.','',
        f'On the completed Stage-2 B/Bz pairs, D1 at 30k has Bz−B **{d1.effect:+.6f}** ({int(d1.positive)}/{int(d1.n)} positive). D3 at 30k has Bz−B **{d3.effect:+.6f}** ({int(d3.positive)}/{int(d3.n)} positive). These are the two available seeds 11 and 23; they are not the planned three-seed screen. D3 has only one completed BX/BXz pair, so its full-input regime increment cannot be reported as a two-seed comparison.','',
        'D1 also has a favorable raw-input comparison at30k: **BXz−BX +0.161339**, with both completed pairs positive. Its mean BXz Sharpe is **0.578565**, just0.001039 above equal weight, while its Bz−B comparison is adverse. D3’s favorable base increment has a weak absolute level: mean Bz Sharpe **0.129096**, versus B **−0.080216**, well below equal weight. Across the available two-seed Bz means at all declared horizons, the highest is D3 at5k, **0.545140**, still below the Stage-3 gate of0.55. These observations do not establish a qualifying three-seed rescue and do not prove what the missing third seed would show.','',
        '**A stop-message defect needs correction in the interpretation:** the saved message says “Absolute 6.5-hour campaign deadline reached,” but the run stopped at the Stage-2 two-hour deadline, not the overall deadline. The work order describes Stage 2 as approximately two hours; the implementation converted that allocation into a separate hard cutoff. That stricter execution choice prevented the incomplete screen from proceeding while overall time remained. This report records the issue without changing the budget, resuming training, evaluating additional actors, or retroactively changing the selection rules.','',
        'All rescue evidence is an outcome-directed retrospective search on the already inspected 2020–June 2026 history. Additional seeds on that same history would estimate seed variation conditional on the selected design; they would not restore an untouched financial test. WO-009 remains the locked original main experiment.','',
        '## 2. What ran, what remains, and what is safely saved','',md(completeness),'',
        md(jobs[['job','status','cycles','transitions','optimizer_steps','evaluated_policies','archived_points']]),'',
        f'Logical saved work totals **{logical["cycles"]:,} SAC cycles**, **{logical["transitions"]:,} weekly interactions**, and **{logical["optimizer_steps"]:,} optimizer steps. These are respectively {100*logical["cycles"]/720000:.2f}%, {100*logical["transitions"]/840000:.2f}% and {100*logical["optimizer_steps"]/2160000:.2f}% of the Stage-2 plan. Completing the same fixed screen requires **{remaining["cycles"]:,} cycles**, **{remaining["transitions"]:,} interactions**, and **{remaining["optimizer_steps"]:,} optimizer steps**, plus 72 financial path evaluations. None of that remaining work was launched for this report.','',
        'The partial jobs are D1/seed47/B at 10,046 cycles and D3/seed23/BXz at 27,023 cycles. Their saved pointer hashes, full-state payload identities and archived actor hashes passed verification. No workers remain alive. Across the recorded sessions, physical interaction and optimizer counts equal the logical saved totals. There is no evidence of discarded completed work in this run. This establishes saved-state integrity; it is not an additional actual resume experiment.','',
        'A partial actor archive is not a completed training job. Although early actors exist for both partial jobs, the dispatcher evaluates policies only after the full trajectory completes; those actors were not rolled forward during this reporting task. The seven missing jobs are the remaining three D1 seed47 arms and all four D3 seed47 arms.','',
        '## 3. Timing, resource limits and why promotion did not occur','',
        f'- Launch: **{timing["start_Tehran"]}**.\n- Local Stage-2 deadline: **{timing["local_stage2_deadline_Tehran"]}**.\n- Saved stop status: **{timing["stop_Tehran"]}**.\n- Overall campaign deadline: **{timing["global_deadline_Tehran"]}**.\n- Elapsed launch-to-status time: **{timing["elapsed_seconds"]:.3f} seconds**.\n- Overall time still available at that stop: **{timing["seconds_to_global_deadline_at_stop"]/3600:.3f} hours**.','',
        f'The selected pool had two single-thread CPU learners. The short synthetic benchmark measured **{timing["benchmark_pool_rate"]:.2f} cycles/s** combined. Actual saved learning cycles divided by total elapsed campaign time were **{effective:.2f} cycles/s**, or {100*effective/timing["benchmark_pool_rate"]:.1f}% of that benchmark. The effective rate includes warm-up, financial evaluation, process startup, full checkpoint writes, telemetry and any resource waits; it is not isolated optimizer throughput. The original 65%-throughput estimate was not conservative enough for this complete workload.','',
        'Static inspection adds a representativeness limit: the benchmark used a4,096-row replay capacity, eight warm-up interactions and synthetic eight-decision chunks, while substantive jobs use capacity105,000,5,000warm-up interactions and52-decision chunks. The network and batch size match, but replay working-set size, cache behavior and real account processing differ. These are verified benchmark/production differences; their separate contributions to the runtime gap were not measured.','',
        f'Parent-pool telemetry recorded **{int(pool.samples)} samples**, with RAM at or above the literal 12,000,000,000-byte threshold in **{int(pool.over_memory_samples)} samples ({memory_fraction:.1f}%)**. Its peak observed host usage was **{pool.max_host_used_bytes/1e9:.3f} GB** and peak observed GPU temperature **{pool.max_gpu_temperature:.1f}°C**. This is machine-wide host RAM, not just learner memory. Other applications, dataset copies and allocator/checkpoint behavior are not separately measured. Pressure was frequent, but telemetry does not support attributing the entire slowdown to memory alone.','',
        'The RAM control is a sampled pause trigger, not a strict reservation guaranteeing usage never exceeds 12 GB. The controller can only react after observing pressure. Static inspection also identifies a scheduler gap: it discards the last pressure result between samples (`r is None` permits dispatch), so a free slot can be launched without waiting for a fresh below-threshold observation. This is a verified control-flow issue; its exact contribution to the observed runtime has not been isolated. No thermal-limit crossing was observed in the retained streams.','',
        'Because the complete 24-job grid was not available at the local cutoff, `rank()` was not reached. There is no `PROMOTION.json` or `FINAL_POLICY.json`. This means **no selection decision was made**, rather than “all fully tested candidates failed.” The saved `BUDGET_STOPPED` label is correct at the stage level; the accompanying global-deadline wording is misleading.','',
        '## 4. Design definitions and scientific limits','',
        '| Design | Implemented difference | Financial-training status |\n|---|---|---|\n| D1 | B shares mom63, mom126, equity–bond spread, equity–bond correlation and down21 across B/Bz; BX/BXz drop X coordinates 6,7,11,12. Original utility and actor/critic MLP. | Eight complete jobs, one partial, three not started. |\n| D2 | Frozen Student-t emissions divided by temperature 4; recursive filtering and training-only z normalization. | Ineligible after the specified forecast gate failed. |\n| D3 | Original B/BX inputs; daily excess-return downside utility plus zero-initialized regime residual into the actor exposure logit and critic z×exposure term. | Seven complete jobs, one partial, four not started. |\n| D4 | D1 shared/cleaned features, D2 tempered score, D3 reward/residuals, selective 1e-4 X-weight half-L2. | Ineligible because it depends on D2. |','',
        'Training uses only observations through 2019-12-31, fixed LR 3e-4, two 128-unit hidden layers, gamma .99, batch256, 5k warm-up and 30k SAC cycles per complete job. Every paired arm uses the same CPU backend, named streams, opportunity set and dates. Evaluation keeps the original daily-close kernel, current-account feedback, next-close execution and 0.001 risky L1 transaction fee. Ensembles average effective holdings, not latent actions or independent-account returns.','',
        'D3 changes reward and architecture together, so a D3 gain cannot isolate either mechanism. D1 changes the feature packages of both sides; its baseline is not the original WO-009 B. CPU rescue jobs versus CUDA WO-009 jobs are comparisons of complete training packages. The meaningful matched information comparisons are within a common rescue design and seed.','',
        '## 5. Complete Stage-1 findings','',
        f'Stage 1 completed **660 archived-horizon paths, 96 historical-window paths and 940 frozen-feature paths**, plus 20 ensemble Jacobian panels. The earlier independent verification found maximum ledger residual {stage1["maximum_ledger_residual"]:.3g} and Sharpe discrepancy {stage1["maximum_Sharpe_error"]:.3g}. All 20 factual BX/BXz ensemble daily paths exactly matched WO-009. No RL training occurred in Stage 1.','',
        '### 5.1 Archived final-history horizons','',md(pd.DataFrame(s1table)),'',
        'Each row uses all ten original seed pairs. No inspected horizon makes Bz−B positive on average. The best of these Bz−B estimates is −0.02107 at10k; the unscaled20/25/30k ensemble gives −0.11419. The late50k BXz−BX mean is only +0.00589 with6/10 positive pairs, below the proposed +0.08/70% goal. Earlier checkpoints therefore do not provide the requested archived-model rescue. This weakens a simple “only the final horizon caused the failure” explanation without proving training history or horizon irrelevant.','',
        '### 5.2 Policies trained through 2013','',md(pd.DataFrame(older)),'',
        'The WO-008 unscaled ensemble has Bz−B +0.09498 over seeds47/59/71, all positive; at50k it is +0.16473, also all positive. The corresponding BXz−BX effects are negative. WO-007 R0/T25 results are retained separately from GPU WO-008 policies. These are different historical training packages, not a randomized history experiment or a common11/23/47 replication. Sixteen requested WO-00720/25/30k ensembles were unavailable because20k/30k actors had not been archived; no model was retrained to reconstruct them.','',
        '### 5.3 Frozen-feature sensitivities and 2022 behavior','',
        md(blocks.loc[blocks.variant.str.startswith('X_') & blocks.variant.str.endswith('__zero')]),'',
        'Zero means replacing a standardized coordinate by its training-center value. These are changes in frozen-policy Sharpe relative to the same factual policy, using its own account. Removing the trend and cross/downside blocks lowers BX Sharpe by roughly0.203 and0.249 respectively. Removing the macro block changes BX little while improving BXz by0.0648. Removing the grouped “redundant vol” block also reduces both policies, so redundancy does not imply the trained policy can simply lose those coordinates without a cost.','',
        md(year22.loc[year22.variant.str.startswith('X_') & year22.variant.str.endswith('__zero')]),'',
        'The 2022 columns are **changes in simple annual return and mean exposure**, in fractional units. For example, zeroing the cross/downside block lowers BX2022 return by about6.98 percentage points and increases its mean exposure by28.72 points. This is frozen-policy sensitivity consistent with that block participating in the observed protection; it is not causal proof or evidence that a retrained reduced-input learner must perform similarly.','',
        'The largest local X sensitivities were: '+', '.join(jac.feature.head(8).tolist())+'. The Jacobian holds factual current holdings fixed, sums absolute derivatives over14 effective holdings, and averages339signals; it omits future account-feedback derivatives.','',
        'Both average-correlation and PC1-share coordinates are verified exact transformed duplicates of B coordinates. Realized log-volatility and sample volatility are related but were not established as exact duplicates. B already includes drawdown, so the critic’s “zero directional information” statement is too strong. Zeroing market_mean21 improves BX and BXz in this saved system, but a deletion result under correlated inputs does not identify a unique optimal core/noise partition. The fixed five-feature D1 package was not repeatedly reselected from these outcomes.','',
        '### 5.4 Tempered-filter gate','',md(pd.DataFrame(smooth['rows'])),'',
        'Temperature4 reduces saturation from212/339weeks to5/339, but AUC falls0.83036→0.82447 and Brier loss rises0.15241→0.15432 with the unchanged frozen event map. It therefore fails the stated gate. No test-based temperature adjustment or extra log-odds branch was added. D2/D4 have no financial RL results; their exclusion is neither a measured RL failure nor proof that all smoother representations are ineffective.','',
        '## 6. Stage-2 checkpoint and ensemble results','',
        '### 6.1 Every available matched contrast','',md(pairs[['design','policy','contrast','paired_seeds','n','left_mean','right_mean','effect','positive','negative']]),'',
        '**Use the `n` and `paired_seeds` columns.** D1 contrasts use seeds11/23 throughout. D3 Bz−B, BX−B and Bz−BX use11/23, but BXz−BX uses only11. Subtracting the two-seed BX mean from the one-seed BXz mean would not give a matched effect; that calculation is deliberately not used.','',
        'The broad work-order goal allows an AND/OR interpretation of the base and full-input regime increments. Its explicit Stage-3 promotion rule is stricter: Bz−B >0.10 with three positive initial pairs, BXz−BX >0, and Bz Sharpe >0.55, followed by the composite score. The implemented runner uses that stricter declared rule. D1’s favorable two-seed BXz−BX alone does not authorize promotion under it.','',
        '### 6.2 Common complete four-arm panels','',md(balanced),'',
        'These panels use the same seed set for all four arms: two seeds for D1 and only one for D3. Neither is the required three-seed selection panel. They are descriptive and cannot be promoted under the declared rule. None of the new settings has all12 required arm/seed outcomes.','',
        '### 6.3 Economic levels at30k and20/25/30k','',
        md(economics[['design','policy','arm','n','weekly_excess_sharpe','CAGR_pct','total_return_pct','MaxDD_pct','exposure_pct','turnover']]),'',
        'CAGR, total return, drawdown and exposure columns are percentages. Turnover is the sum of risky L1 weight distance; multiplying by0.001 gives the sum of fee fractions, not a one-time proportional loss from terminal wealth. Sharpe is computed from complete-ISO-week compounded net returns minus compounded RF, with sample SD and sqrt52 annualization. All accounts share1,631daily rows and338complete weeks. The opening and final partial weeks are excluded from Sharpe but retained in wealth and drawdown.','',
        'The fixed WO-009 reference Sharpes are equal weight0.577526, market0.664741, cash-capable C0−0.181163, C1−0.139060 and Cmean−0.138742; fully invested/restricted C0 are approximately0.004620/0.021689. These benchmark policies were not changed to favor rescue outcomes. A candidate’s absolute level and its within-method regime increment are separate questions. No three-seed absolute-benchmark criterion or full six-arm rescue claim has been established.','',
        '## 7. Temporal stability of the partial evidence','',
        'The following is a descriptive30k panel. Every other checkpoint and both ensembles are retained in `ANNUAL_AND_LOYO_PAIRED_EFFECTS.csv`; no horizon was selected for a new final evaluation. Annual Sharpes are estimated from short year-specific subsets.2026is only January–June. LOYO removes one ISO-year’s complete-week observations, recomputes individual Sharpes, then averages the matched differences.','',
        md(temporal.loc[(temporal.policy=='30000') & (temporal.contrast=='Bz-B')]),'',
        'For D3 at30k, the mean Bz−B annual Sharpe effect is negative in2020and2021 and positive in2022–2026H1. Every displayed D3 leave-one-ISO-year-out mean remains positive, ranging from approximately+0.1493 to+0.2811, with both retained pairs positive in each case. This is useful partial temporal evidence for the relative increment, while the low absolute Bz level and missing comparisons remain.','',
        'Annual and LOYO variation must accompany the aggregate D3 improvement. Two positive seeds do not establish robustness to a third seed, another history, alternate implementation, or a broader raw-input/placebo comparison. No new confidence interval or p-value was calculated for this incomplete screen.','',
        '## 8. Verified fixes, observed execution defects and evidence gaps','',
        '| Category | Finding | Consequence |\n|---|---|---|\n| Verified preparation fix | Normal-user atomic replacement of sandbox-owned WO-010 outputs passed after a scoped Modify ACL grant. | The earlier permission failure was retained; no new training-job failure file appears in this user run. |\n| Verified saved-state integrity | Both partial pointers and all completed actor manifests pass; physical/logical work agrees; no live worker. | Existing work is available for a separately authorized continuation. |\n| Execution-policy mismatch | Approximate Stage-2 allocation became a hard7200-second cutoff, while the overall deadline was later. | The fair three-seed grid and Stage3 were prevented by the local cutoff. |\n| Verified message defect | Common deadline helper always labels an expired deadline “6.5-hour campaign.” | Saved text must not be used to infer which deadline expired. |\n| Verified reporting gap | Automatic Markdown omitted the saved partial Stage-2 tables while listing later unavailable final tables. | This report supplies the actual completed evidence and sample counts. |\n| Verified controller gap | Parent treats missing fresh telemetry as permission to dispatch, rather than retaining the last pressure result. | Resource safety is reactive and the memory limit is not a strict enforced reservation. Quantitative impact is unresolved. |\n| Measured efficiency limitation | End-to-end throughput was below half the short benchmark rate. | Original runtime projections did not guarantee the declared screen could finish in two hours. |\n| Missing evidence | Third-seed screen, second D3BXz pair, all rescue placebo arms, Stage3 and rescue uncertainty tables. | No full rescue success or full-grid failure conclusion follows. |','',
        'The job folders contain no preserved learner `FAILED.json` marker. The existing root failure log describes the earlier preparation-time report permission issue and should not be counted as a new numerical learner failure. Resource exclusions in the benchmark likewise remain distinct from failed financial training. The original20 factual ensemble matches and220 bootstrap-endpoint reproduction checks are engineering verification of old results, not new WO-010 performance evidence.','',
        '## 9. What can be concluded and what needs the next discussion','',
        'The completed forensics do not reveal a simple earlier-horizon replacement that meets the rescue goals. The older-window Bz improvement is real within its saved three-seed package but is accompanied by negative full-input regime increments. Smoother probabilities reduce saturation without improving the required forecast metrics. Trend/downside inputs materially affect the frozen raw-input policy, yet exact feature necessity and the cause of the original regime failure remain unresolved.','',
        f'The partial fresh screen offers a concrete **D3 learning signal**:30k Bz−B is{d3.effect:+.6f} across both completed pairs. It also offers adverse evidence: D1’s same-horizon base regime increment is{d1.effect:+.6f}; the completed D3 raw-input regime pair is unfavorable; and the requested third seed and placebo controls are missing. This motivates completing or declining the existing screen as a bounded analysis decision, rather than treating the favorable two-seed result as a rescued paper conclusion.','',
        'The next discussion should decide whether to retain this as a stopped exploratory diagnostic or authorize completion of the **same** fixed grid from its saved states, with an explicit revised stage-time allocation. Completing the grid needs approximately'+f' {remaining["cycles"]:,} learning cycles. At the measured end-to-end rate, that alone projects about{remaining["cycles"]/effective/3600:.2f}hours; it is an uncertain extrapolation, with further evaluation and memory-pressure overhead.','',
        'The original `resume` command does **not** by itself extend the persisted local deadline. It will stop again when that expired Stage-2 deadline is checked, even if the overall deadline has time left; after the overall deadline it will refuse new work. A time-limit amendment or new bounded work order is needed before a useful continuation. This report does not alter those files or supply a command that silently resets the budget. Promotion thresholds and test-inspection disclosures should remain explicit in any continuation.','',
        'If a complete three-seed design later meets the declared criteria, a5–10seed extension and placebo/cost/inference package can assess the selected configuration on the same historical path. Any new paper wording must keep its exploratory selection role and the adverse locked WO-009 evidence. The separate mandatory final PPO/TD3 appendix remains outside WO-010 and was not launched here.','',
        '## 10. Verification, provenance and handoff contents','',
        f'Readback verified **{verification["paths_verified"]} new saved financial paths**, **{verification["training_manifests_verified"]} completed training manifests** and **{verification["completion_manifests_verified"]} completion manifests**. Maximum metric discrepancy was **{verification["max_metric_error"]:.3g}** and maximum independent daily-ledger residual **{verification["max_ledger_residual"]:.3g}**. All aggregate saved rows agree with the canonical Stage-2 CSV. **{verification["protected_hashes_verified"]} protected WO-009 content hashes** and the effective WO-010 release passed recheck.','',
        'The readback independently recomputes prior-holdings gross returns, risky L1 fees, net wealth compounding and path metrics. Metric definitions and calendar aggregation reuse the qualified pure functions. No learner, HMM fitting, actor financial rollout, new cost case, additional model, bootstrap search or training process was launched. Original sealed runner code, run status, budgets, canonical data and prior results were left intact.','',
        'Supporting tables include all120metrics, all24job statuses, physical work sessions, correctly matched contrasts, full-four-arm common panels, annual/LOYO effects, proposed-holdings associations, telemetry summaries, integrity evidence and source hashes. The archive includes the120new daily/decision/weekly/metric paths and job identity/status/manifest evidence. Large actor/replay binaries remain in the project; missing results are not fabricated. Prior Stage-1 tables and the technical implementation are included for the critic.','',
        'Canonical report location: `outputs/diagnostic_rescue_20261029/results_handoff_20261030/WO-010_RESULTS_REPORT_20261030.md`. See `VERIFICATION.json`, `TIMING_AND_WORK_ACCOUNTING.json`, `SOURCE_HASHES.json` and the delivery manifest for machine-readable evidence.','']
    # Count/unit spacing without changing code identifiers or table data.
    text='\n'.join(texts)
    for a,b in [('at10k','at 10k'),('at30k','at 30k'),('at50k','at 50k'),('ensemble20','ensemble 20'),('unscaled20','unscaled 20'),('late50','late 50'),('with6/10','with 6/10'),('seeds47','seeds 47'),('seeds11','seeds 11'),('common11','common 11'),('WO-00720','WO-007 20'),('because20','because 20'),('and6/10','and 6/10'),('roughly0','roughly 0'),('by0','by 0'),('BX2022','BX 2022'),('about6','about 6'),('by28','by 28'),('over14','over 14'),('averages339','averages 339'),('Temperature4','Temperature 4'),('from212','from 212'),('to5/339','to 5/339'),('/339weeks','/339 weeks'),('falls0','falls 0'),('rises0','rises 0'),('batch256','batch 256'),('by0.001','by 0.001'),('sqrt52','sqrt(52)'),('share1,631daily','share 1,631 daily'),('338complete','338 complete'),('weight0','weight 0'),('market0','market 0'),('C0−','C0 −'),('C1−','C1 −'),('Cmean−','Cmean −'),('approximately0','approximately 0'),('subsets.2026is','subsets. 2026 is'),('hard7200','hard 7200'),('D3BXz','D3 BXz'),('original20','original 20'),('and220','and 220'),('signal**:30k','signal**: 30k'),(' is+',' is +'),(' is−',' is −'),('about0','about 0'),('about1','about 1'),('about2','about 2'),('a5–10seed','a 5–10 seed'),('all120','all 120'),('all24','all 24'),('the120new','the 120 new')]:text=text.replace(a,b)
    (DEST/'WO-010_RESULTS_REPORT_20261030.md').write_text(text,encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--write-only',action='store_true');a=p.parse_args()
    if not a.write_only:main()
    else:
        w=read(DEST/'TIMING_AND_WORK_ACCOUNTING.json')
        tables=[pd.read_csv(DEST/n) for n in ('JOB_COMPLETION_INVENTORY.csv','ALL_120_VERIFIED_PATHS.csv','ALL_AVAILABLE_ARM_MEANS_WITH_N.csv','ALL_MATCHED_PAIR_CONTRASTS.csv','COMMON_FOUR_ARM_PANELS.csv','ANNUAL_AND_LOYO_PAIRED_EFFECTS.csv','RESOURCE_SUMMARY.csv')]
        write_report(*tables,w['timing'],w['logical'],w['remaining'],read(DEST/'VERIFICATION.json'))
