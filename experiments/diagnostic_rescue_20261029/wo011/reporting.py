"""WO011 complete/partial evidence, genuine/placebo panels and bounded inference."""
import time
import torch
import numpy as np
import pandas as pd
from .common import *
from .models import panel,effective_design
from .evaluation import evaluate
from experiments.final_study_20261028.calendar_metrics import weekly,metrics,sharpe
from experiments.final_study_20261028.inference import indices,vector_levels,effects,summarize_draws
from experiments.final_pre_campaign_20261027.inference import PLACEBO_LENGTHS

FINAL=OUT/'final_rescue_package'

def interval(returns,rf,mode,end,strata=None):
    pairs=next(np.asarray(x).shape[0] for x in returns.values() if np.asarray(x).ndim==2)
    point=effects(vector_levels(returns,rf,np.arange(len(rf))[None,:],np.arange(pairs)[None,:]));point={k:float(v[0]) for k,v in point.items()}
    draws={k:[] for k in point};batch=[]
    for i,(ti,si) in enumerate(indices(len(rf),pairs,10000,13,mode,strata)):
        batch.append((ti,si))
        if len(batch)<64 and i<9999:continue
        check(end);t=np.stack([t for t,s in batch]);s=np.stack([s for t,s in batch]);values=effects(vector_levels(returns,rf,t,s))
        for k,v in values.items():draws[k].extend(v)
        batch=[]
    return dict(mode=mode,reps=10000,length=13 if mode!='seed_only' else None,n_pairs=pairs,strata=strata,point=point,
        intervals={k:summarize_draws(v) for k,v in draws.items()},scope='conditional on the fitted/trained/selected systems; no adjustment for outcome-directed test-history search')

def analyze(end):
    from .campaign import collect
    FINAL.mkdir(exist_ok=True);screen=collect();csv(FINAL/'ALL_SCREEN_LEVELS.csv',screen)
    # Always deliver 3-seed means for all complete candidate panels.
    if len(screen):
        columns=[k for k in ('weekly_excess_sharpe','CAGR','net_total_return','weekly_excess_vol','max_daily_drawdown','weekly_excess_Sortino','Calmar','weekly_net_VaR05_loss','weekly_net_ES05_loss','mean_exposure','turnover') if k in screen]
        agg=screen.groupby(['design','policy','arm']).agg(n=('seed','size'),**{k:(k,'mean') for k in columns}).reset_index();csv(FINAL/'THREE_SEED_CANDIDATE_METRICS.csv',agg)
        rows=[]
        for (design,policy),g in screen.groupby(['design','policy']):
            v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
            for seed,r in v.iterrows():rows.append(dict(design=design,policy=policy,seed=seed,**{a:r.get(a,None) for a in ARMS[:4]},
                Bz_B=r.get('Bz',np.nan)-r.get('B',np.nan),BXz_BX=r.get('BXz',np.nan)-r.get('BX',np.nan)))
        csv(FINAL/'THREE_SEED_PAIRED_TABLE.csv',pd.DataFrame(rows))
    if not (RUN/'PROMOTION.json').exists() or read(RUN/'PROMOTION.json')['selected'] is None:
        save(FINAL/'ANALYSIS_STATUS.json',dict(status='NO_PROMOTED_CONFIGURATION',screen_paths=len(screen),expected_screen_paths=288,utc=utc()));return
    selected=read(RUN/'PROMOTION.json')['selected'];design=selected['design'];policy=tuple(map(int,selected['policy'].split('_')))
    records={};rows=[];genuine=[];placebos=[]
    for seed in FIVE:
        for arm in ARMS:
            j=job(design,seed,arm);p=path(j,policy)
            if not (p/'COMPLETE.json').exists():continue
            complete(p);m=read(p/'METRICS.json');records[(seed,arm)]=p;rows.append(dict(seed=seed,arm=arm,**m))
        if all((seed,a) in records for a in ARMS[:4]):genuine.append(seed)
        if all((seed,a) in records for a in ARMS):placebos.append(seed)
    frame=pd.DataFrame(rows);csv(FINAL/'SELECTED_ALL_AVAILABLE_SEED_METRICS.csv',frame)
    v=frame.pivot(index='seed',columns='arm',values='weekly_excess_sharpe');paired=[]
    for seed,r in v.iterrows():
        row=dict(seed=seed,**{a:r.get(a,None) for a in ARMS})
        for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX'),('Bz','Bp'),('BXz','BXp')]:row[a+'-'+b]=r.get(a,np.nan)-r.get(b,np.nan)
        paired.append(row)
    csv(FINAL/'SELECTED_PAIRED_SEED_TABLE.csv',pd.DataFrame(paired))
    save(FINAL/'PANEL_COUNTS.json',dict(genuine_seeds=genuine,placebo_complete_seeds=placebos,placebo_strata=[PLACEBO_LENGTHS[s] for s in placebos],
        all_available_paths=len(frame),expected_full_paths=30,selected=selected,utc=utc()))
    if len(genuine)<2:return
    def load(seeds,arms):
        r={};rf=None;dates=None
        for arm in arms:
            v=[]
            for seed in seeds:
                w=pd.read_csv(records[(seed,arm)]/'weekly.csv');w=w.loc[w.complete]
                if rf is None:rf=w.RF.to_numpy();dates=w[['year','week']].to_numpy()
                else:np.testing.assert_array_equal(rf,w.RF.to_numpy());np.testing.assert_array_equal(dates,w[['year','week']].to_numpy())
                v.append(w.net_return.to_numpy())
            r[arm]=np.stack(v)
        return r,rf
    returns,rf=load(genuine,ARMS[:4]);ref_rows=[]
    from experiments.final_study_20261028.registry import references,path_folder
    for item in references():
        if item['kind']=='benchmark' and (item['fee']!=.001 or item['mixture']!=.25):continue
        p=path_folder(OLD/'phase1',item);complete(p);w=pd.read_csv(p/'weekly.csv');w=w.loc[w.complete]
        np.testing.assert_array_equal(rf,w.RF.to_numpy());name=item.get('variant',item['path_id']);returns[name]=w.net_return.to_numpy()
        ref_rows.append(dict(name=name,**read(p/'METRICS.json')))
    csv(FINAL/'FROZEN_REFERENCE_LEVELS.csv',pd.DataFrame(ref_rows))
    for mode in ('time_only','joint','seed_only'):
        p=FINAL/f'GENUINE_{mode.upper()}_L13_10000.json'
        if not p.exists():save(p,interval(returns,rf,mode,end))
    if len(placebos)>=2:
        rr,prf=load(placebos,ARMS);strata=[PLACEBO_LENGTHS[s] for s in placebos]
        for mode in ('time_only','joint','seed_only'):
            p=FINAL/f'PLACEBO_{mode.upper()}_L13_10000.json'
            if not p.exists():save(p,interval(rr,prf,mode,end,strata if mode!='time_only' else None))
    ci=[]
    for file in FINAL.glob('*_L13_10000.json'):
        r=read(file)
        for contrast,val in r['intervals'].items():ci.append(dict(family=file.stem,contrast=contrast,n_pairs=r['n_pairs'],point=r['point'][contrast],low=val['low'],high=val['high'],valid=val['valid'],invalid=val['invalid']))
    csv(FINAL/'PAIRED_BOOTSTRAP_INTERVALS.csv',pd.DataFrame(ci))
    # Common-set seed metrics, never mix 5 genuine with fewer placebo means.
    for label,seeds,arms in [('GENUINE',genuine,ARMS[:4]),('PLACEBO_COMMON',placebos,ARMS)]:
        if not seeds:continue
        q=frame.loc[frame.seed.isin(seeds)&frame.arm.isin(arms)];csv(FINAL/(label+'_COMMON_SEED_METRICS.csv'),q)
        csv(FINAL/(label+'_MEAN_METRICS.csv'),q.groupby('arm').mean(numeric_only=True).drop(columns=['seed']).reset_index().assign(n=len(seeds)))
    annual=[];loyo=[];behavior=[];association=[];edges=[]
    from experiments.final_study_20261028.behavior import records as cond_records,summarize,association_summary
    original=panel('D1');market=pd.DataFrame(dict(signal=original.dates[original.valid],p_high=original.p_high[original.valid]));definition=read(OLD/'inputs/GROUPING.json')
    daily_cache={}
    for (seed,arm),p in records.items():
        check(end);d=pd.read_parquet(p/'daily_path.parquet');daily_cache[(seed,arm)]=d;w=pd.read_csv(p/'weekly.csv');w=w.loc[w.complete]
        for year,g in d.groupby(pd.DatetimeIndex(d.date).year):
            # Annual return is compounded from the actual daily path. Annual
            # Sharpe uses globally complete weeks whose ISO-year is selected.
            q=w.loc[w.year==year];h=np.stack(g.holdings)
            annual.append(dict(seed=seed,arm=arm,year=year,net_return=float(np.prod(1+g.net_return)-1),weekly_excess_sharpe=sharpe(q.excess_return),mean_exposure=float(h[:,:13].sum(1).mean()),daily_rows=len(g)))
        for year in range(2020,2027):loyo.append(dict(seed=seed,arm=arm,excluded_iso_year=year,weekly_excess_sharpe=sharpe(w.loc[w.year!=year,'excess_return'])))
        dec=pd.read_parquet(p/'decisions.parquet');recs,assoc,ints,edge=cond_records(d,dec,market,definition)
        behavior.extend(dict(seed=seed,arm=arm,**x) for x in summarize(recs,ints));association.extend(dict(seed=seed,arm=arm,**x) for x in association_summary(assoc));edges.append(dict(seed=seed,arm=arm,**edge))
        csv(FINAL/f'CONDITIONAL_INTERVALS_s{seed}_{arm}.csv',ints)
    csv(FINAL/'ANNUAL_RESULTS.csv',pd.DataFrame(annual));csv(FINAL/'LOYO_RESULTS.csv',pd.DataFrame(loyo));csv(FINAL/'CONDITIONAL_BEHAVIOR.csv',pd.DataFrame(behavior));csv(FINAL/'SCORE_EXPOSURE_ASSOCIATIONS.csv',pd.DataFrame(association));csv(FINAL/'CONDITIONAL_EDGES.csv',pd.DataFrame(edges))
    contrasts=[]
    for label,data,yr in [('annual',annual,'year'),('LOYO',loyo,'excluded_iso_year')]:
        for year,g in pd.DataFrame(data).groupby(yr):
            v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
            for a,b in [('Bz','B'),('BX','B'),('BXz','BX'),('Bz','Bp'),('BXz','BXp')]:
                if a not in v or b not in v:continue
                q=v[[a,b]].dropna();d=q[a]-q[b];contrasts.append(dict(panel=label,year=year,contrast=a+'-'+b,n=len(q),mean=d.mean(),positive=int((d>0).sum())))
    csv(FINAL/'ANNUAL_LOYO_PAIRED_EFFECTS.csv',pd.DataFrame(contrasts))
    fee_rows=[]
    for seed in genuine:
        for arm in ARMS[:4]:
            j=job(design,seed,arm);src=source(j);p=panel(design).for_arm(arm,seed)
            for fee in (0.,.0005,.001,.0025,.005):
                check(end)
                if fee==.001:m=read(records[(seed,arm)]/'METRICS.json')
                else:
                    dest=FINAL/'fee_paths'/f's{seed}_{arm}_fee{fee}';files=[src/f'actor_{k:06d}.pt' for k in policy]
                    states=[torch.load(f,map_location='cpu',weights_only=False)['actor'] for f in files]
                    m=evaluate(p,states,arm,dest,dict(work_order='WO011',selected=selected,seed=seed,arm=arm,fee=fee,actors={f.name:sha(f) for f in files}),fee=fee,deadline=end,design=effective_design(design))
                fee_rows.append(dict(seed=seed,arm=arm,fee=fee,**m));csv(FINAL/'FEE_GRID.csv',pd.DataFrame(fee_rows))
    cost=[]
    for fee,g in pd.DataFrame(fee_rows).groupby('fee'):
        v=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
        for a,b in [('Bz','B'),('BXz','BX')]:
            d=v[a]-v[b];cost.append(dict(fee=fee,contrast=a+'-'+b,mean=d.mean(),n=len(d),positive=int((d>0).sum())))
    csv(FINAL/'FEE_PAIRED_EFFECTS.csv',pd.DataFrame(cost))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for arm in ARMS[:4]:
        dd=daily_cache[(genuine[0],arm)];wealth=np.stack([daily_cache[(s,arm)].wealth.to_numpy() for s in genuine]);draw=wealth/np.maximum.accumulate(np.c_[np.ones(len(genuine)),wealth],axis=1)[:,1:]-1
        for ax,values in zip(axes,(wealth,draw)):
            ax.plot(pd.to_datetime(dd.date),np.median(values,axis=0),label=arm);ax.fill_between(pd.to_datetime(dd.date),np.quantile(values,.1,axis=0),np.quantile(values,.9,axis=0),alpha=.12)
    axes[0].legend(ncol=4);axes[0].set_ylabel('Net wealth, start1');axes[1].set_ylabel('Daily drawdown');fig.suptitle('WO011 exploratory selected policy; seed bands, not confidence intervals');fig.tight_layout();fig.savefig(FINAL/'WEALTH_DRAWDOWN.png',dpi=200);fig.savefig(FINAL/'WEALTH_DRAWDOWN.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for contrast,g in pd.DataFrame(cost).groupby('contrast'):ax.plot(g.fee*10000,g['mean'],marker='o',label=contrast)
    ax.axhline(0,color='black',lw=.7);ax.set_xlabel('Fee coefficient (bp per risky L1 unit)');ax.set_ylabel('Mean paired excess Sharpe difference');ax.legend();fig.tight_layout();fig.savefig(FINAL/'COST_SENSITIVITY.png',dpi=200);fig.savefig(FINAL/'COST_SENSITIVITY.pdf');plt.close(fig)
    save(FINAL/'ANALYSIS_STATUS.json',dict(status='COMPLETE' if len(genuine)==5 and len(placebos)==5 else 'PARTIAL_PANEL_COMPLETE_ANALYSIS',screen_paths=len(screen),genuine_seeds=genuine,placebo_seeds=placebos,
        fee_rows=len(fee_rows),expected_fee_rows=len(genuine)*20,bootstrap_reps=10000,selected=selected,utc=utc()))

def table(p):
    if not p.exists():return '_Not yet available._'
    q=pd.read_csv(p);return q.to_markdown(index=False,floatfmt='.6f') if len(q) else '_No rows._'

def report():
    state=read(RUN/'STATUS.json') if (RUN/'STATUS.json').exists() else dict(status='PREPARED_NOT_LAUNCHED')
    texts=['# WO-011 completion and hybrid rescue report','',f'Generated{utc()}. Status: **{state["status"]}**.','',
        'This is an exploratory continuation selected on the already inspected2020–June2026 history. Seed extensions and conditional bootstrap intervals do not create an untouched test or adjust for search. Original WO-009 results and the stopped WO-010 checkpoint folders remain preserved.','',
        '## Implemented changes','',
        'One new3.5-hour deadline starts at the user launch; only the authorized final15-minute reporting reserve creates a training boundary. The former local Stage-2 cutoff is not used. The last telemetry reading is retained across checks. The fixed worker pool is one CUDA worker plus two single-thread CPU workers. RAM pauses at88%or less than/equal1.8GBavailable; thermal pauses at80°C. Saved CPU partials resume on CPU; fresh whole seed/arm groups receive their frozen backend assignment.','',
        'D4_CORE uses exactly the five shared price features and cleaned raw-input map ofD1, the original frozen WO-009z, D3 daily excess-downside utility and zero-initialized actor/critic regime residuals, and selective1e-4 half-L2 on first-layer X weights. It does not use temperature smoothing. Macro coordinates are retained as inD1; PhaseA is diagnostic and does not trigger another feature search.','',
        'The9remaining D1/D3jobs and12fresh D4_COREjobs form the completed screening target:36total trajectories including15reused complete jobs,3seeds×4arms×3designs,8policies per job =288paths. The selected design alone receives fresh genuine seeds59/71, then the10placebo arms. Other designs retain their3seed evidence;5seed tables for all three designs are not fabricated. Optional extra seeds or second-design promotion are omitted to keep the workload bounded.','',
        '## PhaseA frozen-input sensitivity','',table(OUT/'PHASE_A_CLEAN_X_COUNTERFACTUALS.csv'),'','These are offline masked-input counterfactuals on frozen actors. All270case levels and saved paths are retained. Masks may move observations outside their joint support and do not prove causal feature necessity or how a retrained policy will behave. B in BXz−B uses the corresponding unmodified B horizon/ensemble.','',
        '## Complete/partial screen and promotion','',table(RUN/'ALL_24_TIER_RANKINGS.csv'),'']
    if (RUN/'PROMOTION.json').exists():texts+=['```json',__import__('json').dumps(read(RUN/'PROMOTION.json'),indent=2),'```','']
    texts+=['## Three-seed candidate metrics','',table(FINAL/'THREE_SEED_CANDIDATE_METRICS.csv'),'','## Selected genuine common panel','',table(FINAL/'GENUINE_MEAN_METRICS.csv'),'','## Selected placebo common panel','',table(FINAL/'PLACEBO_COMMON_MEAN_METRICS.csv'),'','## Selected paired seeds','',table(FINAL/'SELECTED_PAIRED_SEED_TABLE.csv'),'','## Paired inference','',table(FINAL/'PAIRED_BOOTSTRAP_INTERVALS.csv'),'','## Annual and LOYO effects','',table(FINAL/'ANNUAL_LOYO_PAIRED_EFFECTS.csv'),'','## Trading-cost sensitivity','',table(FINAL/'FEE_PAIRED_EFFECTS.csv'),'']
    for file in ('PANEL_COUNTS.json','ANALYSIS_STATUS.json'):
        if (FINAL/file).exists():texts+=['```json',__import__('json').dumps(read(FINAL/file),indent=2),'```','']
    texts+=['## Interpretation and limits','',
        '“Promoted” means selected under the recorded ranking rule; it does not mean an economic benefit was proved. Tier4, if authorized, is a forced best-score fallback explicitly failing all success tiers. Every trial, seed, failure, uncompleted panel and unfavorable contrast remains. Absolute market/equal-weight outperformance, within-method regime increments and placebo contrasts are different questions.','',
        'The original WO-009 mean Sharpes remain B0.148991,Bz0.015610,BX0.591226,BXz0.574517, with Bz−B−0.133381 and BXz−BX−0.016709. The completed PhaseA and short-run development history cannot erase these locked results. The work-order language “proved”, “breakthrough”, and25-second remaining-job estimates are hypotheses/forecasts rather than adopted conclusions.','',
        'Fresh-process CPU/CUDA synthetic recovery, restored real checkpoints with zero updates, masked observations, selective-L2 gradient, cached unsafe resource readings, mixed-pool throughput, normal-user I/O and dry dispatch are documented under wo011_20261030/qualification and benchmark. Stop with Ctrl+C once, wait for all workers to save, then verify-stop. A hard power failure may lose uncommitted work since the last periodic save. The global deadline continues while stopped and is never reset on resume.','',
        'All long training and final financial evaluations are user-launched. The preparation report includes exact commands. Completed paths and job states are stored under wo011_20261030; the15completed WO-010jobs are reused read-only, and both partials were copied with verified state/actor hashes into a new job tree before continuation.','']
    from experiments.diagnostic_rescue_20261029.common import markdown_prose
    text=markdown_prose('\n'.join(texts))
    for a,b in [('Generated20','Generated 20'),('new3.5','new 3.5'),('final15','final 15'),('at88%or','at 88% or'),('equal1.8GBavailable','equal 1.8 GB available'),('at80°C','at 80°C'),('ofD1','of D1'),('WO-009z','WO-009 z'),('selective1e-4','selective 1e-4'),('inD1','in D1'),('PhaseA','Phase A'),('The9remaining','The 9 remaining'),('D1/D3jobs','D1/D3 jobs'),('and12fresh','and 12 fresh'),('D4_COREjobs','D4_CORE jobs'),('target:36total','target: 36 total'),('including15reused','including 15 reused'),('jobs,3seeds','jobs, 3 seeds'),('3designs','3 designs'),('8policies','8 policies'),('=288paths','= 288 paths'),('seeds59/71','seeds 59/71'),('the10placebo','the 10 placebo'),('their3seed','their 3-seed'),('5seed','5-seed'),('All270case','All 270 case'),('Tier4','Tier 4'),('B0.','B 0.'),('Bz0.','Bz 0.'),('BX0.','BX 0.'),('BXz0.','BXz 0.'),('and25-second','and 25-second'),('the15completed','the 15 completed'),('WO-010jobs','WO-010 jobs')]:text=text.replace(a,b)
    atomic(OUT/'WO-011_COMPLETE_RESCUE_REPORT.md',text.encode('utf8'))
