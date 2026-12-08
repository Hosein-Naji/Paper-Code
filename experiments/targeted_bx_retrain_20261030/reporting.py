"""Saved-path handoffs; never constructs a policy or fits a financial model."""
import shutil
import zipfile
import numpy as np
import pandas as pd
from .common import *
from .inference import interval_rows,uncertainty
from experiments.final_study_20261028.storage import verify_complete
from experiments.final_study_20261028.inference import sharpe_axis
from experiments.final_study_20261028.behavior import records
from experiments.final_study_20261028.calendar_metrics import sessions
from experiments.diagnostic_rescue_20261029.wo011.results_readback_20261030.audit import recompute

CACHE=ROOT/'outputs/diagnostic_rescue_20261029/cache'
CONTRASTS=(('BXz','BX'),('Bz','B'),('BX','B'),('Bz','BX'))
METRICS=('weekly_excess_sharpe','net_total_return','CAGR','max_daily_drawdown',
         'weekly_excess_vol','weekly_excess_Sortino','Calmar','weekly_net_VaR05_loss',
         'weekly_net_ES05_loss','mean_exposure','mean_cash','mean_Treasury',
         'risky_HHI','whole_HHI','turnover','fee_fractions','fee_dollars')

def table(frame,columns=None):
    q=frame if columns is None else frame.loc[:,columns]
    return q.to_markdown(index=False,floatfmt='.6f',missingval='undefined')

def cache():
    for n,h in read(CACHE/'MANIFEST.json')['files'].items():
        if sha(CACHE/n)!=h:raise ValueError('Saved original panel cache changed')
    a=np.load(CACHE/'arrays.npz');s=pd.read_parquet(CACHE/'signals.parquet')
    market=pd.DataFrame(dict(signal=pd.to_datetime(s.signal),p_high=a['p_high']))
    market=market.loc[market.signal>='2020-01-01'].reset_index(drop=True)
    assert len(market)==339
    return (pd.read_parquet(CACHE/'risky.parquet'),pd.read_parquet(CACHE/'factors.parquet'),market)

def conditional_stats(g):
    x=g.excess_return.to_numpy(float);r=g.net_return.to_numpy(float)
    sd=x.std(ddof=1) if len(x)>1 else np.nan;down=np.sqrt(np.mean(np.minimum(x,0)**2)) if len(x) else 0
    quant=np.quantile(r,.05) if len(r) else np.nan;tail=r[r<=quant]
    return dict(intervals=len(r),mean_net_return=np.mean(r),mean_excess_return=np.mean(x),
                weekly_excess_SD=sd,weekly_excess_vol=sd*np.sqrt(52),
                weekly_excess_sharpe=float(sharpe_axis(x)),
                weekly_excess_Sortino=np.sqrt(52)*x.mean()/down if down>1e-12 else np.nan,
                weekly_net_VaR05_loss=-quant,weekly_net_ES05_loss=-tail.mean() if len(tail) else np.nan,
                tail_count=len(tail),mean_interval_turnover=g.interval_turnover.mean(),
                mean_interval_fee_fraction=g.interval_fee_fractions.mean())

def collect(items,dest):
    dest.mkdir(parents=True,exist_ok=True)
    risky,factors,market=cache();calendar=sessions('2019-12-23','2026-07-10')
    grouping=read(OLD/'inputs/GROUPING.json');source={};levels=[];checks=[];cond=[];annual=[];loyo=[];weekly_arrays={};ref_w=None
    def keep(p):source[p.relative_to(ROOT).as_posix()]=sha(p)
    for j,p in items:
        check();meta=verify_complete(p);keep(p/'COMPLETE.json')
        for n in meta['files']:keep(p/n)
        d=pd.read_parquet(p/'daily_path.parquet');w=pd.read_csv(p/'weekly.csv',parse_dates=['date'])
        m,res,r,rf=recompute(d,w,.001,risky,factors,calendar)
        stored=read(p/'METRICS.json');errs=[]
        for k,v in m.items():
            if v is None or not np.isfinite(v):
                if stored.get(k) is not None:raise ValueError('Undefined metric mismatch')
            else:
                if stored.get(k) is None:raise ValueError('Unexpected undefined stored metric')
                errs.append(abs(float(v)-float(stored[k])))
        if max(errs,default=0)>1e-10 or res>1e-10:raise ValueError('Independent daily/weekly metric reconstruction failed')
        assert len(d)==1631 and len(r)==338
        cw=w.loc[w.complete].reset_index(drop=True)
        if ref_w is None:ref_w=cw
        else:
            assert ref_w.date.equals(cw.date)
            np.testing.assert_allclose(ref_w.RF,cw.RF,atol=1e-14,rtol=0)
        weekly_arrays[(j['algorithm'],j['seed'],j['arm'])]=cw.net_return.to_numpy()
        levels.append(dict(**j,path=p.relative_to(ROOT).as_posix(),**m))
        checks.append(dict(**j,daily_rows=len(d),complete_weeks=len(r),metric_error=max(errs,default=0),ledger_error=res))
        dec=pd.read_parquet(p/'decisions.parquet');rr,_,ii,edges=records(d,dec,market,grouping);ii=ii.loc[ii.complete]
        assert len(ii)==338 and len(dec)==339 and edges['opening_unmatched_days']==2 and edges['final_partial_days']==2
        np.testing.assert_allclose(ii.net_return,cw.net_return,atol=1e-14,rtol=0)
        np.testing.assert_allclose(ii.excess_return,cw.excess_return,atol=1e-14,rtol=0)
        assert int((ii.p_high>.5).sum())==142 and int((ii.p_high<=.5).sum())==196
        for group in ('high','low'):
            cs=conditional_stats(ii.loc[ii.binary==group])
            hh=rr.loc[(rr.scheme=='binary')&(rr['group']==group)&(rr.stage=='proposed_target')]
            cond.append(dict(**j,group=group,signal_count=len(hh),**cs,
                **{k:hh[k].mean() for k in ('exposure','cash','Treasury','risky_HHI','whole_HHI')}))
        for year in sorted(cw.year.unique()):
            ww=cw.loc[cw.year==year];dd=d.loc[pd.to_datetime(d.date).dt.year==year]
            hh=np.stack(dd.holdings)
            annual.append(dict(**j,year=int(year),complete_weeks=len(ww),weekly_excess_sharpe=float(sharpe_axis(ww.excess_return.to_numpy())),
                calendar_year_net_return=np.prod(1+dd.net_return)-1,calendar_daily_rows=len(dd),
                mean_exposure=hh[:,:13].sum(1).mean(),turnover=dd.turnover_weight_distance.sum(),fee_fractions=dd.fee_fraction_pretrade_wealth.sum()))
            remain=cw.loc[cw.year!=year]
            loyo.append(dict(**j,excluded_ISO_year=int(year),complete_weeks=len(remain),weekly_excess_sharpe=float(sharpe_axis(remain.excess_return.to_numpy()))))
    frames={'ALL_PATH_METRICS':pd.DataFrame(levels),'PATH_READBACK':pd.DataFrame(checks),
            'REGIME_PER_SEED':pd.DataFrame(cond),'ANNUAL_PER_SEED':pd.DataFrame(annual),'LOYO_PER_SEED':pd.DataFrame(loyo)}
    for name,f in frames.items():csv_save(dest/(name+'.csv'),f)
    for name,keys in [('REGIME_PER_SEED',['algorithm','arm','group']),('ANNUAL_PER_SEED',['algorithm','arm','year']),('LOYO_PER_SEED',['algorithm','arm','excluded_ISO_year'])]:
        csv_save(dest/(name.replace('PER_SEED','MEANS')+'.csv'),frames[name].drop(columns=['seed']).groupby(keys).mean(numeric_only=True).reset_index())
    level=frames['ALL_PATH_METRICS'];means=[];effects=[];summaries=[]
    for (algorithm,arm),g in level.groupby(['algorithm','arm']):
        for metric in METRICS:
            v=g[metric].dropna();means.append(dict(algorithm=algorithm,arm=arm,metric=metric,n=len(g),defined=len(v),mean=v.mean(),SD=v.std(ddof=1),median=v.median(),minimum=v.min(),maximum=v.max()))
    for algorithm,g in level.groupby('algorithm'):
        piv=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
        pairs=CONTRASTS if 'B' in piv else (('BXz_M','BX_M'),)
        for a,b in pairs:
            delta=piv[a]-piv[b]
            for seed,value in delta.items():effects.append(dict(algorithm=algorithm,seed=seed,contrast=a+'-'+b,effect=value,left=piv.loc[seed,a],right=piv.loc[seed,b]))
            summaries.append(dict(algorithm=algorithm,contrast=a+'-'+b,n=len(delta),effect=delta.mean(),SD=delta.std(ddof=1),median=delta.median(),minimum=delta.min(),maximum=delta.max(),positive=int((delta>0).sum()),negative=int((delta<0).sum()),zero=int((delta==0).sum())))
    for n,f in [('METRIC_DISPERSION',means),('PAIRED_SEED_EFFECTS',effects),('PAIRED_SUMMARIES',summaries)]:csv_save(dest/(n+'.csv'),pd.DataFrame(f))
    # Temporal paired effects are recalculated within the retained seed set.
    for name,key in [('ANNUAL_PER_SEED','year'),('LOYO_PER_SEED','excluded_ISO_year')]:
        rr=[]
        for (algorithm,year),g in frames[name].groupby(['algorithm',key]):
            piv=g.pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
            for a,b in (CONTRASTS if 'B' in piv else (('BXz_M','BX_M'),)):
                v=piv[a]-piv[b];rr.append(dict(algorithm=algorithm,year=year,contrast=a+'-'+b,n=len(v),effect=v.mean(),SD=v.std(ddof=1),positive=int((v>0).sum()),negative=int((v<0).sum())))
        csv_save(dest/(name.replace('PER_SEED','PAIRED')+'.csv'),pd.DataFrame(rr))
    save(dest/'SOURCE_HASHES.json',source)
    return level,weekly_arrays,ref_w,pd.DataFrame(summaries)

def references(dest):
    from experiments.final_study_20261028.readback import reproduce
    rows=[];sources={}
    for name,p in [('C0',OLD/'phase1/benchmarks/C0_fee0.001_mix0.25'),('C1',OLD/'phase1/benchmarks/C1_fee0.001_mix0.25'),
                   ('Cmean',OLD/'phase1/benchmarks/Cmean_fee0.001_mix0.25'),('fully_invested_C0',OLD/'phase1/benchmarks/fully_invested_C0_fee0.001_mix0.25'),
                   ('restricted_C0',OLD/'phase1/benchmarks/restricted_C0_fee0.001_mix0.25'),('equal_weight',OLD/'phase1/benchmarks/equal_weight_fee0.001_mix0.25'),
                   ('market',OLD/'phase1/published/market'),('RF',OLD/'phase1/published/RF')]:
        meta=verify_complete(p)
        for n in ('COMPLETE.json',*meta['files']):sources[(p/n).relative_to(ROOT).as_posix()]=sha(p/n)
        if name not in ('market','RF'):reproduce(p);m=read(p/'METRICS.json')
        else:
            # Published series are return references, without fictitious holdings.
            d=pd.read_parquet(p/'daily_path.parquet');w=pd.read_csv(p/'weekly.csv');q=w.loc[w.complete]
            x=q.excess_return.to_numpy();r=q.net_return.to_numpy();wealth=np.cumprod(1+d.net_return.to_numpy());sd=x.std(ddof=1)
            np.testing.assert_allclose(wealth,d.wealth,atol=1e-12,rtol=1e-12)
            dd=np.min(wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1);cagr=wealth[-1]**(365.25/((pd.Timestamp(d.date.iloc[-1])-pd.Timestamp(d.date.iloc[0])).days+1))-1
            down=np.sqrt(np.mean(np.minimum(x,0)**2));var=-np.quantile(r,.05)
            m=dict(weekly_excess_sharpe=float(sharpe_axis(x)),net_total_return=wealth[-1]-1,CAGR=cagr,max_daily_drawdown=dd,weekly_excess_vol=sd*np.sqrt(52),
                weekly_excess_Sortino=np.sqrt(52)*x.mean()/down if down>1e-12 else None,Calmar=cagr/abs(dd) if dd< -1e-12 else None,
                weekly_net_VaR05_loss=var,weekly_net_ES05_loss=-r[r<=-var].mean(),start=str(d.date.iloc[0]),end=str(d.date.iloc[-1]),complete_weeks=len(q),all_daily_rows=len(d))
        assert m['complete_weeks']==338 and m['all_daily_rows']==1631
        rows.append(dict(reference=name,fee_contract='published gross reference' if name=='market' else 'cash accrual' if name=='RF' else '10bp risky L1',**m))
    csv_save(dest/'ALIGNED_BENCHMARK_LEVELS.csv',pd.DataFrame(rows));save(dest/'BENCHMARK_SOURCE_HASHES.json',sources)
    return pd.DataFrame(rows)

def original_context(dest,seeds=SEEDS):
    rows=[]
    for s in (11,23,47,59,71,83,97,109,127,139):
        for a in ('B','Bz','BX','BXz'):
            p=OLD/'phase1/jobs'/f'SAC__s{s}__{a}'/'evaluation/fee0.001_bandNone'
            verify_complete(p);rows.append(dict(seed=s,arm=a,**read(p/'METRICS.json')))
    f=pd.DataFrame(rows);csv_save(dest/'ORIGINAL_SAC_ALL_TEN_PER_SEED.csv',f)
    same=f.loc[f.seed.isin(seeds)];csv_save(dest/'ORIGINAL_SAC_MATCHED_PER_SEED.csv',same)
    rr=[]
    for panel,g in [('original_10',f),('matched_'+str(len(seeds)),same)]:
        for arm,h in g.groupby('arm'):rr.append(dict(panel=panel,arm=arm,n=len(h),**{k:h[k].mean() for k in METRICS}))
    csv_save(dest/'ORIGINAL_SAC_CONTEXT_MEANS.csv',pd.DataFrame(rr));return pd.DataFrame(rr)

DEFINITIONS='''Returns, risks, exposures and fee fractions in the CSVs use fractional units; multiply by 100 for percent, and by 10,000 for basis points. Markdown tables retain those same fractional units. Sharpe, Sortino, Calmar and HHI are ratios. Turnover is summed risky L1 weight distance, excluding cash. Fee dollars use initial wealth one; summed fee fractions are not terminal wealth loss. Drawdown is signed (nonpositive); VaR/ES are loss conventions (-quantile and negative tail mean), which can be negative for an all-gain tail.

Weekly net return and RF are compounded separately over complete NYSE ISO weeks; excess is their difference. Sharpe is sqrt(52) times mean excess divided by sample SD. Sortino uses sqrt(mean(min(excess,0)^2)); CAGR uses inclusive actual calendar days. Calmar divides CAGR by absolute daily maximum drawdown from initial peak one. VaR is the linear 5% quantile and ES includes all observations at or below it, including ties. Near-zero denominators are undefined. Metrics are calculated per seed before averaging, not on an executed portfolio of seed-average returns. Full paths have 1,631 daily rows, 338 complete weeks, two opening and two closing partial-week days; partial weeks remain in wealth/drawdown.

The fixed regime panel uses the actual original origin-signal p_high > 0.5: 142 high and 196 low complete subsequent intervals. Proposed-holdings panels include 339 signals (142 high, 197 low), including the final partial interval. The common interval alignment reproduces complete-week return metrics; execution day retains the old account's earned return. Conditional annualization is a comparison convention. Conditional CAGR, wealth, drawdown and Calmar are deliberately undefined because the weeks are disjoint. Conditional point estimates are exploratory and do not establish a regime interaction or significance. Annual simple returns use calendar days; annual Sharpe/LOYO uses complete ISO-year groups; 2026 is H1 only.

Uncertainty uses 10,000 synchronized stationary-block replicates, primary L=13. Time-only holds seed pairs fixed; seed-only holds history fixed; joint resamples whole seed pairs and common chronological blocks. Undefined draws are retained and disclosed, without replacement. Intervals are percentile intervals, not p-values or equivalence tests. Different algorithms' seeds share the same market history and are never pooled as independent histories. The original appendix retains L=2/4/8/26 sensitivities. These intervals omit HMM-estimation and earlier outcome-directed design/feature selection uncertainty.'''

def write_report(dest,title,level,summary,intervals,refs,context,extra):
    means=level.groupby(['algorithm','arm'])[list(METRICS)].mean().reset_index()
    parts=['# '+title,'',extra,'','## Economic definitions and interpretation','',DEFINITIONS,
           '', '## Paired score increments', '',table(summary),'','## Every seed', '',table(level,['algorithm','seed','arm','weekly_excess_sharpe','CAGR','net_total_return','max_daily_drawdown']),
           '', '## Mean individual economic metrics', '',table(means,['algorithm','arm','weekly_excess_sharpe','CAGR','net_total_return','max_daily_drawdown','weekly_excess_vol','weekly_excess_Sortino','Calmar','weekly_net_VaR05_loss','weekly_net_ES05_loss']),
           '', '## Mean exposure, concentration and trading', '',table(means,['algorithm','arm','mean_exposure','mean_cash','mean_Treasury','risky_HHI','whole_HHI','turnover','fee_fractions','fee_dollars'])]
    if len(intervals):
        primary=intervals.loc[(intervals.length.isna())|(intervals.length==13)]
        parts+=['','## Paired uncertainty (L13 / seed-only)', '',table(primary,['panel','mode','contrast','estimate','low','high','valid','invalid'])]
    parts+=['','## Annual and leave-one-year-out effects','','Annual values are descriptive; no year or policy is selected from these tables.', '',
            table(pd.read_csv(dest/'ANNUAL_PAIRED.csv')),'',table(pd.read_csv(dest/'LOYO_PAIRED.csv')),
            '', '## Common frozen-regime panels', '',
            table(pd.read_csv(dest/'REGIME_MEANS.csv'),['algorithm','arm','group','intervals','mean_net_return','mean_excess_return','weekly_excess_vol','weekly_excess_sharpe','weekly_excess_Sortino','weekly_net_VaR05_loss','weekly_net_ES05_loss']),
            '',table(pd.read_csv(dest/'REGIME_MEANS.csv'),['algorithm','arm','group','signal_count','exposure','cash','Treasury','risky_HHI','whole_HHI','mean_interval_turnover','mean_interval_fee_fraction']),
            '', '## Aligned benchmarks', '',table(refs,['reference','weekly_excess_sharpe','CAGR','net_total_return','max_daily_drawdown','fee_contract']),
            '', '## Original SAC context', '',table(context,['panel','arm','n','weekly_excess_sharpe','CAGR','net_total_return','max_daily_drawdown']),
            '', '## Evidence and limits','',
            'All per-seed metric dispersion, paired effects, interval modes, annual/LOYO values and regime panels are supplied as CSVs. SOURCE_HASHES.json identifies saved accounts; PATH_READBACK.csv independently verifies ledger and metric arithmetic. Comparisons with passive accounts combine allocation skill, cash exposure, risk and costs; a higher Sharpe or smaller drawdown alone is not general benchmark dominance. Observed holdings/concentration/turnover differences are descriptive, not established causal mechanisms. The reused 2020–June2026 history is not a new independent financial holdout. Preserve the original adverse main findings and all unfavorable seeds.']
    atomic_bytes(dest/'RESULTS_REPORT.md',('\n'.join(parts)+'\n').encode('utf8'))

def publish(dest,filename,include_paths=()):
    """The user's normal-account launcher has Desktop access; no external messaging."""
    desktop=Path('C:/Users/User/Desktop');desktop.mkdir(exist_ok=True)
    target=desktop/filename
    shutil.copy2(dest/'RESULTS_REPORT.md',target)
    archive=dest/(filename.replace('.md','_EVIDENCE.zip'))
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file() and p!=archive and p.suffix!='.zip':z.write(p,p.relative_to(ROOT).as_posix())
        for root in include_paths:
            for name in ('COMPLETE.json','daily_path.parquet','decisions.parquet','weekly.csv','METRICS.json'):
                p=root/name
                if p.exists():z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as z:
        bad=z.testzip()
        if bad:raise ValueError('Handoff archive CRC failed: '+bad)
    shutil.copy2(archive,desktop/archive.name)
    if sha(target)!=sha(dest/'RESULTS_REPORT.md') or sha(desktop/archive.name)!=sha(archive):raise ValueError('Desktop delivery copy differs')
    print('HANDOFF AVAILABLE:',str(target),flush=True)
    return dict(report=str(target),archive=str(desktop/archive.name),report_sha256=sha(target),archive_sha256=sha(archive))

def verify_appendix_barrier():
    dest=OUT/'appendix_handoff';meta=verify_complete(dest)
    for n,h in read(dest/'SOURCE_HASHES.json').items():
        if sha(ROOT/n)!=h:raise ValueError('Appendix source changed after handoff')
    if read(dest/'VERIFICATION.json')['jobs']!=40:raise ValueError('Incomplete appendix handoff')
    return meta

def appendix_handoff(publish_desktop=True):
    from experiments.final_study_20261028.registry import jobs as appendix_jobs
    dest=OUT/'appendix_handoff'
    if (dest/'COMPLETE.json').exists():
        verify_appendix_barrier()
        if publish_desktop and not (OUT/'APPENDIX_DELIVERY.json').exists():
            paths=[ROOT/r.path for r in pd.read_csv(dest/'ALL_PATH_METRICS.csv').itertuples()]
            save(OUT/'APPENDIX_DELIVERY.json',publish(dest,'WO-012_APPENDIX_RESULTS_20261030.md',paths))
        return
    if read(OLD/'phase2/STATUS.json')['status']!='FULL_STUDY_COMPLETE':raise ValueError('Appendix completion status not established')
    verify_complete(OLD/'phase2/report')
    js=appendix_jobs(2);items=[];training=[]
    for j in js:
        d=OLD/'phase2/jobs'/j['job_id'];verify_complete(d);tc=read(d/'TRAINING_COMPLETE.json')
        for n,h in read(d/'TRAINING_MANIFEST.json')['files'].items():
            if sha(d/n)!=h:raise ValueError('Appendix training manifest damaged')
        c=read(d/'IDENTITY.json')['config'];assert c['device']=='cuda:0' and not c['engineering']
        if j['algorithm']=='PPO':assert tc['transitions']==17408 and tc['rollouts']==17 and tc['optimizer_steps']==680
        else:assert tc['transitions']==55000 and tc['cycles']==50000 and tc['actor_steps']==25000 and tc['optimizer_steps']==75000
        items.append((j,d/'evaluation/fee0.001_bandNone'));training.append(dict(**j,**{k:tc[k] for k in ('transitions','cycles','optimizer_steps','actor_steps','rollouts')},training_identity_sha256=sha(d/'IDENTITY.json'),training_manifest_sha256=sha(d/'TRAINING_MANIFEST.json')))
    assert len(items)==40
    level,_,_,summary=collect(items,dest);csv_save(dest/'ALL_40_TRAINING_IDENTITIES.csv',pd.DataFrame(training))
    ints=pd.DataFrame(interval_rows(OLD/'phase2/derived/inference','appendix'))
    assert len(list((OLD/'phase2/derived/inference').rglob('*.json')))==22
    # Every saved interval point must reproduce from the selected path Sharpes.
    for algorithm in ('PPO','TD3'):
        piv=level.loc[level.algorithm==algorithm].pivot(index='seed',columns='arm',values='weekly_excess_sharpe')
        for p in (OLD/'phase2/derived/inference'/algorithm).glob('*.json'):
            r=read(p);assert r['reps']==10000
            for a,b in CONTRASTS:np.testing.assert_allclose(r['point'][a+'-'+b],(piv[a]-piv[b]).mean(),atol=1e-12,rtol=0)
    # Include algorithm explicitly because canonical filenames alone are terse.
    ints['algorithm']=ints.source.map(lambda p:Path(p).parent.name)
    ints['panel']=ints.algorithm;csv_save(dest/'ALL_INTERVALS.csv',ints)
    refs=references(dest);context=original_context(dest)
    findings=[]
    for r in summary.loc[summary.contrast=='BXz-BX'].itertuples():
        findings.append(f"{r.algorithm}: BXz−BX {r.effect:+.6f}, {r.positive}/{r.n} positive seeds. This is the fixed selected-policy comparison; its full time/seed/joint intervals below govern uncertainty.")
    extra='**FINAL APPENDIX COMPLETE: 40/40 jobs and selected-policy paths; original study now 100 jobs/336 paths.** '+ ' '.join(findings)+\
        ' PPO uses LR 3e-4 and one actor at 17,408 collected transitions (17 rollouts,680 joint minibatch steps/job). TD3 uses LR 1e-4 and the own-account effective-target 33k/41k/50k ensemble (50k critic cycles,25k actor steps/job). The mechanical complete-grid selections are unchanged. All four original full-X arms and all five seeds are retained. BXz−BX is presented first; the original protocol primary contrast remains Bz−B. No PPO/TD3 placebo was trained: NOT RUN. Appendix inference retains L=2/4/8/13/26 time/joint and seed-only modes. All training used the original qualified CUDA path.'
    write_report(dest,'WO-012: final PPO/TD3 appendix and writing handoff',level,summary,ints,refs,context,extra)
    sources=read(dest/'SOURCE_HASHES.json')
    for j in js:
        d=OLD/'phase2/jobs'/j['job_id']
        for name in ('IDENTITY.json','TRAINING_COMPLETE.json','TRAINING_MANIFEST.json','COMPLETE.json'):
            sources[(d/name).relative_to(ROOT).as_posix()]=sha(d/name)
    for p in [OLD/'PHASE2_RELEASE.json',OLD/'phase2/STATUS.json']+list((OLD/'phase2/report').glob('*'))+list((OLD/'phase2/derived/inference').rglob('*.json')):
        if p.is_file():sources[p.relative_to(ROOT).as_posix()]=sha(p)
    save(dest/'SOURCE_HASHES.json',sources)
    n=protected_check();verify=dict(passed=True,jobs=40,paths=40,original_total_jobs=100,original_total_paths=336,
                                  canonical_report_complete=True,protected_files_unchanged=n,new_actor_rollouts_for_handoff=0,utc=utc())
    save(dest/'VERIFICATION.json',verify)
    from experiments.final_study_20261028.storage import complete_path
    complete_path(dest,dict(stage='A',release=sha(OLD/'PHASE2_RELEASE.json'),report=sha(OLD/'phase2/report/COMPLETE.json')),
                  [p.name for p in dest.iterdir() if p.is_file() and p.name!='COMPLETE.json'])
    if publish_desktop:save(OUT/'APPENDIX_DELIVERY.json',publish(dest,'WO-012_APPENDIX_RESULTS_20261030.md',[p for _,p in items]))
    writing_note()
    print('APPENDIX COMPLETION BARRIER VERIFIED:',str(dest),flush=True)

def targeted_handoff(publish_desktop=True):
    complete_seeds=[s for s in SEEDS if all((eval_folder(j)/'COMPLETE.json').exists() for j in jobs() if j['seed']==s)]
    counts=[]
    for j in jobs():
        p=folder(j);status=read(p/'JOB_STATUS.json') if (p/'JOB_STATUS.json').exists() else dict(status='NOT_STARTED',cycles=0,transitions=0,optimizer_steps=0)
        counts.append(dict(**j,backend=backend(j['seed']),**status))
    csv_save(OUT/'JOB_PROGRESS.csv',pd.DataFrame(counts))
    if not complete_seeds:
        save(OUT/'TARGETED_RESULT_STATUS.json',dict(status='NO_COMPLETE_PAIRS',complete_pairs=0,expected_pairs=5,placebo='NOT RUN',budget=read(OUT/'BUDGET.json') if (OUT/'BUDGET.json').exists() else None))
        dest=OUT/'targeted_no_complete_pairs';dest.mkdir(exist_ok=True)
        csv_save(dest/'JOB_PROGRESS.csv',pd.DataFrame(counts))
        if (OUT/'BUDGET.json').exists():shutil.copy2(OUT/'BUDGET.json',dest/'BUDGET.json')
        atomic_bytes(dest/'RESULTS_REPORT.md',b'# WO-012 targeted SAC: no complete seed pairs\n\nThe fixed five-seed plan is incomplete. No paired performance result or interval can be reported. Partial checkpoints and physical charges are retained. The independent completed appendix handoff remains usable. See JOB_PROGRESS.csv and BUDGET.json. Resume uses the same launcher and never resets the deadline; an expired budget permits no more training. Matched revised placebo: NOT RUN.\n')
        if publish_desktop:save(OUT/'TARGETED_DELIVERY.json',publish(dest,'WO-012_TARGETED_SAC_RESULTS_20261030.md'))
        return
    items=[(j,eval_folder(j)) for j in jobs() if j['seed'] in complete_seeds]
    key=object_hash({j['job_id']:sha(p/'COMPLETE.json') for j,p in items})
    dest=OUT/'targeted_handoffs'/key
    level,arrays,w,summary=collect(items,dest)
    for n in ('DESIGN.json','RELEASE.json','BUDGET.json','JOB_PROGRESS.csv'):shutil.copy2(OUT/n,dest/n)
    physical=[]
    for j in jobs():
        p=folder(j)/'WORK.json'
        if p.exists():physical += [dict(job=j['job_id'],**s) for s in read(p)['sessions']]
    csv_save(dest/'PHYSICAL_WORK_SESSIONS.csv',pd.DataFrame(physical))
    if len(complete_seeds)>=2:
        ret={a:np.stack([arrays[('SAC',s,n)] for s in complete_seeds]) for a,n in [('BX','BX_M'),('BXz','BXz_M')]}
        uncertainty(ret,w.RF.to_numpy(),dest/'inference',lengths=(13,))
    ints=pd.DataFrame(interval_rows(dest/'inference','targeted_M'))
    csv_save(dest/'ALL_INTERVALS.csv',ints)
    refs=references(dest);context=original_context(dest,tuple(complete_seeds));old=pd.read_csv(dest/'ORIGINAL_SAC_MATCHED_PER_SEED.csv');comp=[]
    for j,p in items:
        oldarm=j['arm'].replace('_M','');before=old.loc[(old.seed==j['seed'])&(old.arm==oldarm)].iloc[0]
        after=level.loc[(level.seed==j['seed'])&(level.arm==j['arm'])].iloc[0]
        comp.append(dict(seed=j['seed'],revised_arm=j['arm'],backend=backend(j['seed']),original_Sharpe=before.weekly_excess_sharpe,
                         revised_Sharpe=after.weekly_excess_sharpe,level_change=after.weekly_excess_sharpe-before.weekly_excess_sharpe,
                         original_CAGR=before.CAGR,revised_CAGR=after.CAGR))
    csv_save(dest/'MATCHED_ORIGINAL_PACKAGE_COMPARISON.csv',pd.DataFrame(comp))
    r=summary.iloc[0]
    extra=f"**{'COMPLETE EXPLORATORY FIVE-SEED EXPERIMENT' if len(complete_seeds)==5 else 'PARTIAL EXPLORATORY EXPERIMENT'}: {len(complete_seeds)}/5 complete pairs.** Seeds: {complete_seeds}. BXz_M−BX_M is {r.effect:+.6f}, with {int(r.positive)}/{int(r.n)} positive pairs. "+\
        'These are fresh original-R0 trajectories, 5k warm-up +50k cycles/job, fixed own-account 33k/41k/50k ensemble. Only standardized X indices1/14/15/16 are zero during all training/replay/evaluation. The original17 B coordinates,13 other X coordinates,holdings,architecture,reward and frozen HMM are retained. No early checkpoint or favorable policy was reselected. The exact backend map is in DESIGN.json and JOB_PROGRESS.csv; paired arms match devices. Comparisons with original all-CUDA SAC include a backend difference for CPU-trained pairs. '+\
        'A positive pair increment may reflect recovered information about excluded coordinates through z, in addition to representation; it does not establish that filtering is superior to direct full-information access. The mask was chosen after final outcomes were inspected. Fresh training is not an independent holdout. Matched newly trained placebo: NOT RUN. Optional fee reruns: NOT RUN; primary cost0.001 only. With fewer than two complete pairs, results are descriptive only.'
    write_report(dest,'WO-012: targeted training-consistent masked SAC pair',level,summary,ints,refs,context,extra)
    with (dest/'RESULTS_REPORT.md').open('a',encoding='utf8') as f:
        f.write('\n## Revised levels versus original matched seeds\n\n'+table(pd.DataFrame(comp))+'\n\nThe gap must be read beside both revised levels: a larger gap caused mainly by deterioration of BX_M does not establish an improved BXz_M level. The full original ten-seed context is kept separately. No additional feature mask,seed,training horizon,placebo or tuning grid was run.\n')
    n=protected_check();save(dest/'VERIFICATION.json',dict(passed=True,complete_pairs=len(complete_seeds),planned_pairs=5,
        evaluated_paths=len(items),planned_paths=10,protected_files_unchanged=n,appendix_independent=True,utc=utc()))
    state=dict(status='COMPLETE_EXPLORATORY' if len(complete_seeds)==5 else 'PARTIAL_BUDGET_OR_STOP',complete_pairs=len(complete_seeds),expected_pairs=5,
               handoff=dest.relative_to(ROOT).as_posix(),placebo='NOT RUN',budget=read(OUT/'BUDGET.json'))
    save(OUT/'TARGETED_RESULT_STATUS.json',state)
    if publish_desktop:save(OUT/'TARGETED_DELIVERY.json',publish(dest,'WO-012_TARGETED_SAC_RESULTS_20261030.md',[p for _,p in items]))
    return state

def writing_note():
    rows=[['Original WO009 SAC','10seed BXz−BX −0.016709;Bz−B −0.133381','Useful frozen volatility-event ranking is distinct from portfolio value. No demonstrated general regime gain.','Main locked study;same financial history;not strong passive dominance.'],
          ['Earlier WO010/011','Selected D1five-seed BXz−BX +0.142845;joint interval crosses0;added2seeds negative','A selected context-specific point gain,with weak extension/placebo evidence.','D4_CORE failed;PhaseA masking is frozen-policy sensitivity;not causal proof or a newly trained model.']]
    dest=OUT/'appendix_handoff'
    if (dest/'COMPLETE.json').exists():
        for r in pd.read_csv(dest/'PAIRED_SUMMARIES.csv').query("contrast == 'BXz-BX'").itertuples():
            ints=pd.read_csv(dest/'ALL_INTERVALS.csv');q=ints.loc[(ints.algorithm==r.algorithm)&(ints.contrast=='BXz-BX')&((ints.length==13)|ints.length.isna())]
            bands=';'.join(f'{v.mode}[{v.low:+.4f},{v.high:+.4f}]' for v in q.itertuples())
            rows.append([r.algorithm+' final appendix',f'BXz−BX {r.effect:+.6f};{r.positive}/{r.n}positive;'+bands,
                         'Algorithm-specific fixed-policy evidence;read signs and all uncertainty modes together.',
                         'Fivepairedseeds;no newly trained placebo;no pooling independent market histories.'])
    else:rows.append(['Final PPO/TD3 appendix','PREPARED / NOT YET VERIFIED COMPLETE','No new robustness conclusion yet.','All40jobs/paths and handoff required before newSAC.'])
    if (OUT/'TARGETED_RESULT_STATUS.json').exists():
        result=read(OUT/'TARGETED_RESULT_STATUS.json')
        if result.get('handoff'):
            r=pd.read_csv(ROOT/result['handoff']/'PAIRED_SUMMARIES.csv').iloc[0]
            rows.append(['Fresh masked SAC',f"{result['status']};BXz_M−BX_M {r.effect:+.6f};{int(r.positive)}/{int(r.n)}positive",
                'Exploratory score-input increment conditional on this omitted-input setting;compare both absolutelevels with original matchedseeds.',
                'Outcome-selected mask,same financialhistory,mixed backends where disclosed;new matchedplaceboNOT RUN;not direct full-information superiority.'])
        else:rows.append(['Fresh masked SAC',result['status'],'No completed pair conclusion.','Preserve partialstates;no automatic budget extension.'])
    else:rows.append(['Fresh masked SAC','PREPARED / NOT LAUNCHED','No new result yet.','Only one mask,twoarms,fiveseeds,50kfixedschedule;StageAfirst.'])
    text='# WO-012 evidence-to-claim note for writing chat\n\n'+table(pd.DataFrame(rows,columns=['Evidence layer','Measured status/result','Supports / permissible wording','Contradicts or leaves unresolved']))+'\n\nAll figures are means of individual accounts. Retain B/Bz and adverse comparisons. AUC is volatility-event ranking,not return direction or a portfolio-value test. Favorable exploratory estimates do not replace the original main result. The execution package does not choose a new manuscript headline.\n'
    atomic_bytes(OUT/'WRITING_CHAT_NOTE.md',text.encode('utf8'))
    try:shutil.copy2(OUT/'WRITING_CHAT_NOTE.md',Path('C:/Users/User/Desktop/WO-012_WRITING_CHAT_NOTE_20261030.md'))
    except OSError as ex:append(OUT/'delivery_failures.jsonl',dict(utc=utc(),error=repr(ex)))
