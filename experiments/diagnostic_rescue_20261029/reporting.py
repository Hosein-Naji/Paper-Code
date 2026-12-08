"""Saved-path analysis only, with explicit search/seed-extension disclosure."""
import time
import torch
import numpy as np
import pandas as pd
from .common import *
from .data import Panel
from .evaluation import evaluate
from experiments.final_study_20261028.calendar_metrics import weekly,metrics,sharpe

def final_sources(info=None):
    info=read(OUT/'FINAL_POLICY.json') if info is None else info;s=info['selection'];paths={};seeds=[]
    for seed in info['seeds']:
        own={}
        for arm in ARMS:
            if info['origin']=='qualification_original':root=OLD/'phase1/jobs'/f'SAC__s{seed}__{arm}'/'evaluation/fee0.001_bandNone'
            else:root=(OUT/'stage1a'/f's{seed}_{arm}'/s['policy'] if info['origin']=='stage1' else OUT/'jobs'/f"{s['configuration']}__s{seed}__{arm}"/'evaluation'/s['policy'])
            if not (root/'COMPLETE.json').exists():break
            own[arm]=root
        if len(own)==6:
            seeds.append(seed)
            for arm,path in own.items():paths[(seed,arm)]=path
    return info,seeds,paths

def final_analysis(deadline=None,allow_new_paths=True,*,qualification_original=False):
    fixture=dict(selection=dict(configuration='legacy',policy='33000_41000_50000'),seeds=list(SEEDS),origin='qualification_original') if qualification_original else None
    if qualification_original and allow_new_paths:raise ValueError('Reporter qualification must use saved original paths only')
    info,seeds,paths=final_sources(fixture);root=OUT/('qualification/report_readback' if qualification_original else 'final_tables_and_figures');root.mkdir(parents=True,exist_ok=True)
    save(root/'PANEL_STATUS.json',dict(completed_paired_seeds=seeds,n=len(seeds),required_minimum=5,intended_maximum=10,
        status='ELIGIBLE_EXPLORATORY_EXTENSION' if len(seeds)>=5 else 'INCOMPLETE_BELOW_FIVE_SEEDS',
        untouched_test=False,new_seed_confirmation_on_same_selected_history=False))
    if len(seeds)<5:return
    levels=[];behavior=[];annual=[];loyo=[];returns={};rf=None;expected=None;dailyframes={}
    from experiments.final_study_20261028.behavior import records as conditional_records,summarize as conditional_summarize,association_summary
    common_panel=Panel('legacy');market=pd.DataFrame(dict(signal=common_panel.dates[common_panel.valid],p_high=common_panel.p_high[common_panel.valid]))
    definition=read(OLD/'inputs/GROUPING.json');full_behavior=[];associations=[];edges=[]
    for arm in ARMS:
        rr=[]
        for seed in seeds:
            path=paths[(seed,arm)];check(deadline)
            marker=read(path/'COMPLETE.json')
            for n,h in marker['files'].items():
                if sha(path/n)!=h:raise ValueError('Selected saved path damaged')
            d=pd.read_parquet(path/'daily_path.parquet');w=pd.read_csv(path/'weekly.csv');w=w.loc[w.complete.astype(str).str.lower().eq('true')]
            calendar=w[['year','week']].to_numpy()
            if expected is None:expected=calendar;rf=w.RF.to_numpy()
            else:np.testing.assert_array_equal(expected,calendar);np.testing.assert_array_equal(rf,w.RF.to_numpy())
            recomputed=metrics(d,weekly(d));stored=read(path/'METRICS.json')
            for k,v in recomputed.items():
                if isinstance(v,float) and stored.get(k) is not None and abs(v-stored[k])>1e-10:raise ValueError('Metric reconstruction mismatch')
            levels.append(dict(seed=seed,arm=arm,**recomputed));rr.append(w.net_return.to_numpy());dailyframes[(seed,arm)]=d
            dec=pd.read_parquet(path/'decisions.parquet');p=common_panel
            records,assoc,intervals,edge=conditional_records(d,dec,market,definition)
            full_behavior.extend(dict(seed=seed,arm=arm,**r) for r in conditional_summarize(records,intervals))
            associations.extend(dict(seed=seed,arm=arm,**r) for r in association_summary(assoc));edges.append(dict(seed=seed,arm=arm,**edge))
            csv(root/f'CONDITIONAL_INTERVALS_s{seed}_{arm}.csv',intervals);csv(root/f'CONDITIONAL_SIGNALS_s{seed}_{arm}.csv',records)
            ix=p.dates.get_indexer(pd.DatetimeIndex(dec.signal));actual=p.p_high[ix]
            proposed=np.stack(dec.proposed_effective_target);current=np.stack(dec.current_holdings)
            for high in (False,True):
                mask=(actual>.5)==high
                if not mask.any():continue
                behavior.append(dict(seed=seed,arm=arm,actual_high_state=high,signals=int(mask.sum()),
                    proposed_exposure=float(proposed[mask,:13].sum(1).mean()),current_exposure=float(current[mask,:13].sum(1).mean()),
                    proposed_cash=float(proposed[mask,13].mean()),proposed_Treasury=float(proposed[mask,12].mean()),
                    Pearson_actual_p_proposed_exposure=float(np.corrcoef(actual,proposed[:,:13].sum(1))[0,1])))
            for year,g in d.groupby(pd.DatetimeIndex(d.date).year):
                gw=weekly(g);ex=gw.loc[gw.complete,'excess_return']
                h=np.stack(g.holdings)
                annual.append(dict(seed=seed,arm=arm,year=year,daily_rows=len(g),net_return=float(np.prod(1+g.net_return)-1),
                    weekly_excess_sharpe=sharpe(ex),complete_weeks=len(ex),mean_exposure=float(h[:,:13].sum(1).mean())))
            for year in range(2020,2027):
                mask=w.year.to_numpy()!=year
                loyo.append(dict(seed=seed,arm=arm,excluded_iso_year=year,weekly_excess_sharpe=sharpe((w.net_return-w.RF).to_numpy()[mask]),complete_weeks=int(mask.sum())))
        returns[arm]=np.stack(rr)
    # Reuse every frozen conventional/passive base-cost path; no retuning or
    # new benchmark policy is fitted after observing rescue outcomes.
    refs={'C0':'cash_C0','C1':'cash_C1','Cmean':'cash_Cmean','fully_invested_C0':'matched_fully_invested_C0','restricted_C0':'original_restricted_C0','equal_weight':'equal_weight'}
    # WO009 names differ from older foundation benchmark labels.
    from experiments.final_study_20261028.registry import references,path_folder
    refs={}
    reference_levels=[]
    for item in references():
        if item['kind']=='benchmark' and (item['fee']!=.001 or item['mixture']!=.25):continue
        path=path_folder(OLD/'phase1',item)
        if not (path/'COMPLETE.json').exists():raise ValueError('Missing frozen reference')
        for n,h in read(path/'COMPLETE.json')['files'].items():
            if sha(path/n)!=h:raise ValueError('Frozen benchmark hash mismatch')
        w=pd.read_csv(path/'weekly.csv');w=w.loc[w.complete.astype(str).str.lower().eq('true')]
        np.testing.assert_array_equal(w[['year','week']].to_numpy(),expected);np.testing.assert_array_equal(w.RF.to_numpy(),rf)
        name=item.get('variant',item.get('path_id'))
        name={'market':'market','RF':'RF'}.get(name,name)
        returns[name]=w.net_return.to_numpy();reference_levels.append(dict(name=name,**read(path/'METRICS.json')))
    frame=pd.DataFrame(levels);csv(root/'SIX_ARM_SEED_METRICS.csv',frame);csv(root/'SIX_ARM_MEANS.csv',frame.groupby('arm').mean(numeric_only=True).drop(columns=['seed']).reset_index())
    csv(root/'REUSED_WO009_REFERENCE_LEVELS.csv',pd.DataFrame(reference_levels));csv(root/'CONDITIONAL_BINARY_OVERVIEW.csv',pd.DataFrame(behavior))
    csv(root/'CONDITIONAL_BEHAVIOR.csv',pd.DataFrame(full_behavior));csv(root/'SCORE_EXPOSURE_ASSOCIATIONS.csv',pd.DataFrame(associations));csv(root/'CONDITIONAL_EDGES.csv',pd.DataFrame(edges))
    csv(root/'ANNUAL_RESULTS.csv',pd.DataFrame(annual));csv(root/'LOYO_RESULTS.csv',pd.DataFrame(loyo))
    paired=[]
    v=frame.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
    for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX'),('Bz','Bp'),('BXz','BXp')]:
        d=v[a]-v[b]
        for seed,x in d.items():paired.append(dict(seed=seed,contrast=a+'-'+b,difference=x))
    csv(root/'PAIRED_SEED_CONTRASTS.csv',pd.DataFrame(paired))
    # Exact inherited synchronous stationary-bootstrap equations, read-only.
    # All modes retain selection uncertainty as an explicit omission.
    from experiments.final_study_20261028.inference import bootstrap_mode
    from experiments.final_pre_campaign_20261027.inference import PLACEBO_LENGTHS
    for mode in ('time_only','joint','seed_only'):
        path=root/(mode.upper()+'_L13_10000.json')
        if not path.exists():
            check(deadline);save(path,bootstrap_mode(returns,rf,mode=mode,length=13,reps=10000))
    # Placebo joint resamples whole pairs within preassigned block versions.
    pc={a:returns[a] for a in ('Bz','Bp','BXz','BXp')};strata=[PLACEBO_LENGTHS[s] for s in seeds]
    path=root/'PLACEBO_JOINT_STRATIFIED_L13_10000.json'
    if not path.exists():
        check(deadline);save(path,bootstrap_mode(pc,rf,mode='joint',length=13,reps=10000,strata=strata))
    cirows=[]
    for file in root.glob('*_10000.json'):
        result=read(file)
        for contrast,value in result['intervals'].items():
            cirows.append(dict(family=file.stem,contrast=contrast,point=result['point'][contrast],**{k:v for k,v in value.items() if k!='batch_quantile_MC_sd'}))
    csv(root/'PAIRED_BOOTSTRAP_INTERVALS.csv',pd.DataFrame(cirows))
    for name,items,index in [('ANNUAL_PAIRED_EFFECTS.csv',annual,'year'),('LOYO_PAIRED_EFFECTS.csv',loyo,'excluded_iso_year')]:
        aa=pd.DataFrame(items);out=[]
        for when,g in aa.groupby(index):
            v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
            for a,b in [('Bz','B'),('BX','B'),('BXz','BX'),('Bz','Bp'),('BXz','BXp')]:
                delta=v[a]-v[b];out.append({index:when,'contrast':a+'-'+b,'mean':delta.mean(),'positive':int((delta>0).sum()),'paired_seeds':int(delta.notna().sum())})
        csv(root/name,pd.DataFrame(out))
    # Selected frozen policy, own-account fee sensitivity; no refitting.
    fees=[];selection=info['selection'];points=tuple(map(int,selection['policy'].split('_')))
    for seed in seeds:
        for arm in ARMS[:4]:
            panel=Panel(selection['configuration'] if info['origin']=='stage2' else 'legacy').for_arm(arm,seed)
            source=(OLD/'phase1/jobs'/f'SAC__s{seed}__{arm}' if info['origin']=='stage1' else OUT/'jobs'/f"{selection['configuration']}__s{seed}__{arm}")
            for fee in (0.,.0005,.001,.0025,.005):
                if qualification_original:m=read(OLD/'phase1/jobs'/f'SAC__s{seed}__{arm}'/'evaluation'/f'fee{fee}_bandNone/METRICS.json')
                elif fee==.001:m=read(paths[(seed,arm)]/'METRICS.json')
                else:
                    dest=root/'fee_paths'/f's{seed}_{arm}_fee{fee}'
                    if not allow_new_paths and not (dest/'COMPLETE.json').exists():continue
                    check(deadline);files=[source/f'actor_{k:06d}.pt' for k in points]
                    states=[torch.load(f,map_location='cpu',weights_only=False)['actor'] for f in files]
                    m=evaluate(panel,states,arm,dest,dict(selection=selection,seed=seed,arm=arm,fee=fee,files={str(f.relative_to(ROOT)):sha(f) for f in files}),fee=fee,deadline=deadline)
                fees.append(dict(seed=seed,arm=arm,fee=fee,**m))
    csv(root/'FEE_GRID.csv',pd.DataFrame(fees))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'savefig.dpi':200})
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for arm in ARMS[:4]:
        dates=pd.DatetimeIndex(dailyframes[(seeds[0],arm)].date);wealth=np.stack([dailyframes[(s,arm)].wealth.to_numpy() for s in seeds]);draw=wealth/np.maximum.accumulate(np.c_[np.ones(len(seeds)),wealth],axis=1)[:,1:]-1
        for ax,array in zip(axes,(wealth,draw)):
            ax.plot(dates,np.median(array,axis=0),label=arm);ax.fill_between(dates,np.quantile(array,.1,axis=0),np.quantile(array,.9,axis=0),alpha=.12)
    axes[0].set_ylabel('Net wealth, start 1');axes[1].set_ylabel('Daily drawdown');axes[0].legend(ncol=4);fig.suptitle('WO009 engineering readback fixture' if qualification_original else 'Exploratory selected policy; median and 10–90% seed bands')
    fig.tight_layout();fig.savefig(root/'wealth_and_drawdown.png');fig.savefig(root/'wealth_and_drawdown.pdf');plt.close(fig)
    save(root/'FINAL_ANALYSIS_COMPLETE.json',dict(n_seeds=len(seeds),seeds=seeds,selected_configuration=selection,bootstrap_reps=10000,
        bootstrap_scope='conditional on fitted/trained/selected system; does not account for rescue search on same test returns',
        fee_grid_paths=len(fees),expected_fee_grid_rows=len(seeds)*4*5,all_fee_cases_complete=len(fees)==len(seeds)*4*5,
        publication_status='engineering readback of existing original; no rescue candidate selected' if qualification_original else 'exploratory only; original locked main results retained',utc=utc()))
    report()

def table(path):
    if not path.exists():return '_Not yet available._'
    frame=pd.read_csv(path)
    if not len(frame):return '_No rows._'
    return frame.to_markdown(index=False,floatfmt='.6f')

def report():
    state=read(OUT/'CAMPAIGN_STATUS.json') if (OUT/'CAMPAIGN_STATUS.json').exists() else dict(status='PREPARED_NOT_LAUNCHED')
    text=['# WO-010 exploratory rescue results and preparation report','',f'Generated: {utc()}. Status: **{state["status"]}**.','',
        'WO-009 remains the original locked main experiment. This namespace performs an explicitly outcome-directed retrospective search on the same 2020–June 2026 history. New random seeds and stationary bootstrap intervals do not remove that selection. Any favorable new result is an exploratory selected result, with the entire search retained; it is not a replacement untouched-test confirmation.','',
        '## Protected original and preserved accounting','',
        'All new code/output live in experiments/diagnostic_rescue_20261029 and outputs/diagnostic_rescue_20261029. The original daily_close accounting kernel, next-close execution, current-account feedback, feasible effective-weight ensembles and primary 0.001 risky L1 fee are reused. No source data or old model is fitted or overwritten. Frozen transforms and HMM parameters retain their historical fitting cutoffs.','',
        '## Stage-one evidence','',
        '[Full stage-one forensic report](STAGE1_FORENSIC_REPORT.md). Raw paths, checkpoint/ensemble summaries, historical-window actor comparisons, all individual feature/block interventions and policy Jacobians remain in this directory. Permutations are offline counterfactual diagnostics using a fixed permutation of the test inputs, not implementable signals; they do not prove causal attribution.','']
    if (OUT/'SMOOTH_REPRESENTATION_CHECK.json').exists():text+=['### Temperature gate','',json.dumps(read(OUT/'SMOOTH_REPRESENTATION_CHECK.json'),indent=2),'']
    text+=['## Candidate implementation and dispositions','',
        '| Candidate | Common base and raw-input arms | Regime | Reward / architecture |',
        '|---|---|---|---|',
        '| D1 | B+five declared investable-price features; BX drops X[6,7,11,12] | Original frozen z | Original utility and MLP |',
        '| D2 | Original B/BX | Tau=4 emission-tempered forward filter, standardized on 808 training signals | Original utility and MLP; eligible only if stated forecast gate passes |',
        '| D3 | Original B/BX | Original frozen z | Daily excess-return downside utility; zero-initialized actor exposure and critic z×exposure residual |',
        '| D4 | Same shared/cleaned features as D1 | Same tau=4 gate as D2 | D3 utility/residuals plus 1e-4 half-L2 on first-layer X columns only |','',
        'D1 retains original coordinate meanings rather than repacking five overlapping X coordinates into slots17:24. Every paired arm within a candidate/seed uses the same CPU/GPU backend, LR3e-4, network size, initialization streams, training dates and schedule. The CPU/GPU pool is a new qualified execution option for this rescue only. It does not rewrite old CUDA results. D3 and D4 combine reward and architecture changes, so their effects do not isolate one causal mechanism. No teacher search is added. No alternative tau, log-odds branch or feature-subset search is silently added if a gate fails.','',
        'The critic description that B has zero directional information is too strong: B already includes market_drawdown. Missing explicit momentum/bond features remains a testable design limitation. Correlation of z with exposure is not by itself a verified bug. The proposed sqrt(17) likelihood-ratio argument is not used as a mathematical guarantee.','',
        '## Experiment limits, selection and recovery','',
        'Stage1 has a cumulative20-minute compute allowance. Stage2 is at most2hours of the launched campaign, 3paired seeds11/23/47, four genuine arms per eligible design, 30kcycles after5kwarmup, six individual checkpoints and two executed-weight ensembles. All permitted results stay visible. D2/D4 are excluded if their explicit pretraining gate fails. Stage3 ranks complete four-arm panels using the specified score and thresholds; if no candidate qualifies it stops without forcing a winner. The minimum desired extension is five complete six-arm seeds and the maximum ten. Reporting records actual common complete seeds.','',
        'The total experiment allowance is6.5hours, charged for measured Stage1, synthetic qualification and benchmark time before launch. The first substantive launch fixes an absolute deadline; pauses, shutdowns and resumptions do not reset it. Stage2 also retains its own absolute2hour deadline. The runner saves weights, critics, targets, Adam, alpha, wrapped replay, named RNG streams, environment/account/date cursor and counters at safe boundaries. Ctrl+C requests all workers to commit; wait for terminal return, then verify-stop. A hard power loss may lose uncommitted work since the latest minute checkpoint; exact no-loss under arbitrary power failure is not promised. No failed learner is automatically restarted.','',
        '## Current candidate ranking','',table(OUT/'ALL_RESCUE_RANKINGS.csv'),'']
    if (OUT/'PROMOTION.json').exists():text+=['### Frozen promotion','',json.dumps(read(OUT/'PROMOTION.json'),indent=2),'']
    root=OUT/'final_tables_and_figures'
    text+=['## Six-arm selected-policy results','',table(root/'SIX_ARM_MEANS.csv'),'','## Frozen benchmark levels','',table(root/'REUSED_WO009_REFERENCE_LEVELS.csv'),'',
        '## Paired uncertainty','',table(root/'PAIRED_BOOTSTRAP_INTERVALS.csv'),'','## Annual paired effects','',table(root/'ANNUAL_PAIRED_EFFECTS.csv'),'',
        '## Leave-one-year-out effects','',table(root/'LOYO_PAIRED_EFFECTS.csv'),'']
    if (root/'FINAL_ANALYSIS_COMPLETE.json').exists():text+=['## Analysis completion','',json.dumps(read(root/'FINAL_ANALYSIS_COMPLETE.json'),indent=2),'']
    text+=['## Comparison with original WO-009','',
        'Original10-seed mean Sharpes: B0.148991; Bz0.015610; BX0.591226; BXz0.574517. OriginalBz−B=−0.133381; BXz−BX=−0.016709. The frozen equal-weight and market Sharpes are0.577526 and0.664741. These are preserved even if rescue rankings are favorable. Model refitting is cutoff-compliant, but test-informed feature/horizon/reward selection is still selection on this history.','',
        '## Evidence and outstanding limits','',
        'Preparation report, PREFLIGHT.json, BENCHMARK.json, PREPARATION_RELEASE.json, protected-file before/after manifests, command logs, all failed attempts and campaign budget/status form the engineering evidence. Full-replay restoration tests are synthetic, not claims that every possible filesystem/device fault was tested. Synthetic30second throughput is an estimate; sustained thermal load, disk commits and evaluation may prevent the desired panel from completing within the cap. A partial grid or missing bootstrap/fee case remains explicitly incomplete.','']
    atomic(OUT/'WO-010_RESCUE_RESULTS_REPORT.md',markdown_prose('\n'.join(text)).encode('utf8'))
