"""Phase1 reporter. Reads saved files only; appendix never gates core evidence."""
import shutil
import zipfile
import numpy as np
import pandas as pd
from .common import *
from .registry import jobs,paths,path_folder,references
from .storage import verify_complete,complete_path
from .calendar_metrics import sharpe
from .inference import uncertainty,level_vectors,describe,PLACEBO_LENGTHS
from experiments.final_pre_campaign_20261027.evidence import annual_daily,paired_stability

def core_inventory(root):
    result={};completed_jobs=0;trained_jobs=0
    for j in jobs(1):
        d=root/'jobs'/j['job_id']
        if (d/'TRAINING_MANIFEST.json').exists():
            meta=read(d/'TRAINING_MANIFEST.json')
            for name,digest in meta['files'].items():
                if sha(d/name)!=digest:raise ValueError('Training identity/hash mismatch')
            trained_jobs+=1
        if (d/'COMPLETE.json').exists():verify_complete(d);completed_jobs+=1
    for item in paths(1):
        d=path_folder(root,item)
        if (d/'COMPLETE.json').exists():verify_complete(d);result[item['path_id']]=sha(d/'COMPLETE.json')
    return dict(training_complete=trained_jobs,completed_jobs=completed_jobs,completed_paths=len(result),manifests=result)

def load_inputs(root):
    arrays={};weekly_paths={};daily_paths={};dates=None;rf=None;levels=[]
    for j in jobs(1):
        base=root/'jobs'/j['job_id']/'evaluation/fee0.001_bandNone'
        w=pd.read_csv(base/'weekly.csv',parse_dates=['date']);w=w.loc[w.complete].reset_index(drop=True)
        ix=pd.DatetimeIndex(w.date)
        if dates is None:dates=ix;rf=w.RF.to_numpy(float)
        if not dates.equals(ix):raise ValueError('Complete-week dates differ across seeds/arms')
        np.testing.assert_allclose(w.RF,rf,atol=1e-14,rtol=0)
        arrays.setdefault(j['arm'],[]).append(w.net_return.to_numpy(float))
        if j['arm'] in ARMS:weekly_paths.setdefault(j['seed'],{})[j['arm']]=w
        daily_paths[(j['seed'],j['arm'])]=pd.read_parquet(base/'daily_path.parquet')
    arrays={k:np.stack(v) for k,v in arrays.items()}
    for item in references():
        if item['kind']=='benchmark' and (item['fee']!=.001 or item['mixture']!=.25):continue
        d=path_folder(root,item);w=pd.read_csv(d/'weekly.csv',parse_dates=['date']);w=w.loc[w.complete]
        if not dates.equals(pd.DatetimeIndex(w.date)):raise ValueError('Reference week alignment differs')
        np.testing.assert_allclose(w.RF,rf,atol=1e-14,rtol=0)
        arrays[item.get('variant',item['path_id'])]=w.net_return.to_numpy(float)
    return arrays,rf,dates,weekly_paths,daily_paths

def seed_effects(arrays,rf,seeds=SAC_SEEDS):
    levels=level_vectors(arrays,rf,np.arange(len(rf)),np.arange(len(seeds)));rows=[]
    def add(name,values):
        v=np.asarray(values,float)
        if v.ndim==0:
            rows.append(dict(seed=None,contrast=name,effect=float(v) if np.isfinite(v) else None,deterministic_reference_once=True))
            return
        for seed,value in zip(seeds,v):rows.append(dict(seed=seed,contrast=name,effect=value if np.isfinite(value) else None))
    for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX'),('Bz','Bp'),('BXz','BXp'),('C1','Cmean'),('C1','C0')]:
        if a in levels and b in levels:add(a+'-'+b,np.asarray(levels[a])-levels[b])
    for a in ARMS:
        for b in [k for k,v in arrays.items() if np.asarray(v).ndim==1]:add(a+'-'+b,np.asarray(levels[a])-levels[b])
    for ref in ('C0','Cmean'):
        add('(Bz-B)-(C1-'+ref+')',np.asarray(levels['Bz'])-levels['B']-(levels['C1']-levels[ref]))
    return pd.DataFrame(rows),levels

def infer(root,arrays,rf):
    out=root/'derived/inference'
    # Genuine comparisons and conventional references: common ten whole pairs.
    genuine={k:v for k,v in arrays.items() if k not in ('Bp','BXp')}
    uncertainty(genuine,rf,out/'genuine')
    pooled={k:arrays[k] for k in ARMS+('Bp','BXp')}
    strata=[PLACEBO_LENGTHS[s] for s in SAC_SEEDS]
    uncertainty(pooled,rf,out/'placebo_equal_mixture',strata=strata)
    for version in (13,26):
        ids=[i for i,s in enumerate(SAC_SEEDS) if PLACEBO_LENGTHS[s]==version]
        subset={k:v[ids] for k,v in pooled.items()}
        uncertainty(subset,rf,out/f'placebo_L{version}',strata=[version]*5)
    return out

def interval_table(inference):
    rows=[]
    for file in sorted(inference.rglob('*.json')):
        r=read(file)
        for contrast,val in r['intervals'].items():rows.append(dict(family=file.parent.name,mode=r['mode'],length=r['length'],
            contrast=contrast,point=r['point'][contrast],**{k:v for k,v in val.items() if k!='batch_quantile_MC_sd'},batch_quantile_MC_sd=str(val['batch_quantile_MC_sd'])))
    frame=pd.DataFrame(rows)
    frame=frame.loc[(~frame.family.str.startswith('placebo'))|frame.contrast.isin(['Bz-Bp','BXz-BXp'])].copy()
    order={'genuine':0,'placebo_equal_mixture':1,'placebo_L13':2,'placebo_L26':3}
    frame['_order']=frame.family.map(order).fillna(4)
    return frame.sort_values(['_order','contrast','mode','length'],kind='stable').drop(columns='_order')

def tables(root,dest,arrays,rf,weekly_paths,daily_paths):
    rows=[];refs=[];annual=[];all_annual=[]
    for item in paths(1):
        d=path_folder(root,item);m=read(d/'METRICS.json')
        row=dict(**item,**m)
        if item['kind']=='policy':
            j=next(j for j in jobs(1) if j['job_id']==item['job_id']);row.update(arm=j['arm'],seed=j['seed'],algorithm='SAC')
        else:refs.append(row)
        rows.append(row)
    csv_save(dest/'ALL_296_PATH_METRICS.csv',pd.DataFrame(rows));csv_save(dest/'TABLE_V_BENCHMARK_LEVELS.csv',pd.DataFrame(refs))
    frame=pd.DataFrame([r for r in rows if r['kind']=='policy']);csv_save(dest/'TABLE_IV_ALL_POLICY_LEVELS.csv',frame)
    summary=[];numeric=frame.select_dtypes(include='number').columns.difference(['seed','fee','band'])
    for (arm,case),g in frame.groupby(['arm','case_id']):
        for field in numeric:
            x=g[field].dropna();summary.append(dict(arm=arm,case=case,metric=field,n=len(x),mean=x.mean() if len(x) else None,SD=x.std(ddof=1) if len(x)>1 else None))
    csv_save(dest/'ALL_METRIC_SEED_SUMMARIES.csv',pd.DataFrame(summary))
    effects,levels=seed_effects(arrays,rf);csv_save(dest/'TABLE_III_ALL_PAIRED_SEED_EFFECTS.csv',effects)
    describe_rows=[dict(contrast=k,**describe(g.effect.to_numpy(float))) for k,g in effects.groupby('contrast',sort=False)]
    save(dest/'PAIRED_SEED_DISTRIBUTIONS.json',describe_rows)
    csv_save(dest/'PAIRED_SEED_DISTRIBUTIONS.csv',pd.DataFrame([{k:v for k,v in r.items() if k!='values'} for r in describe_rows]))
    placebo_rows=[]
    for contrast in ('Bz-Bp','BXz-BXp'):
        g=effects.loc[effects.contrast==contrast]
        for version in ('equal_mixture',13,26):
            sub=g if version=='equal_mixture' else g.loc[g.seed.isin([s for s in SAC_SEEDS if PLACEBO_LENGTHS[s]==version])]
            placebo_rows.append(dict(contrast=contrast,version=version,seeds=sub.seed.tolist(),**describe(sub.effect.to_numpy(float))))
    save(dest/'PLACEBO_OBSERVED_MIXTURE_AND_VERSION_DISTRIBUTIONS.json',placebo_rows)
    for (seed,arm),d in daily_paths.items():annual += [dict(seed=seed,arm=arm,**r) for r in annual_daily(d)]
    csv_save(dest/'ANNUAL_DAILY_BEHAVIOR.csv',pd.DataFrame(annual));csv_save(dest/'ANNUAL_AND_LOYO_PAIRED_CONTRASTS.csv',pd.DataFrame(paired_stability(weekly_paths)))
    from .inference import stability
    for seed,arms in weekly_paths.items():
        for arm,w in arms.items():all_annual += [dict(seed=seed,arm=arm,**r) for r in stability(w)]
    csv_save(dest/'ANNUAL_AND_LOYO_WEEKLY_LEVELS.csv',pd.DataFrame(all_annual))
    costs=[]
    for (seed,case),g in frame.loc[frame.arm.isin(ARMS)].groupby(['seed','case_id']):
        lv={r.arm:r.weekly_excess_sharpe for r in g.itertuples()}
        for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX')]:costs.append(dict(seed=seed,case=case,contrast=a+'-'+b,effect=lv[a]-lv[b]))
    csv_save(dest/'COST_AND_NO_ORDER_PAIRED_EFFECTS.csv',pd.DataFrame(costs))
    info=[]
    for arm in ARMS+('Bp','BXp'):
        info.append(dict(arm=arm,B=17,X=17 if 'X' in arm else 0,score='surrogate' if arm.endswith('p') else 'filtered p_high' if arm.endswith('z') else 'zero',holdings=14,stored_slots=60,
            caps=1,leverage=0,hidden='128/128',cash=True,primary_fee_bp=10,deployed_members='33000/41000/50000 own-account effective-weight average'))
    csv_save(dest/'TABLE_I_INFORMATION_AND_CONSTRAINTS.csv',pd.DataFrame(info))
    from .behavior import generate
    generate(root,dest,pd.read_csv(root/'MARKET_SIGNALS.csv',parse_dates=['signal']),read(OUT/'inputs/GROUPING.json'))
    for p in (root/'forecast').iterdir():
        if p.is_file() and p.suffix in ('.json','.csv'):shutil.copyfile(p,dest/('TABLE_VI_'+p.name))

def figures(dest,daily_paths,intervals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for drawdown in (False,True):
        fig,ax=plt.subplots(figsize=(9,4.5))
        for arm in ARMS:
            ds=[daily_paths[(seed,arm)] for seed in SAC_SEEDS];dates=pd.DatetimeIndex(ds[0].date)
            if any(not dates.equals(pd.DatetimeIndex(d.date)) for d in ds):raise ValueError('Figure dates misaligned')
            v=np.stack([d.wealth.to_numpy() for d in ds])
            if drawdown:v=v/np.maximum.accumulate(np.c_[np.ones(len(v)),v],axis=1)[:,1:]-1
            ax.plot(dates,v.mean(0),label=arm);lo,hi=np.quantile(v,[.1,.9],axis=0);ax.fill_between(dates,lo,hi,alpha=.12)
        ax.set_title('Mean independent seed paths; 10–90% seed dispersion (not confidence bands)');ax.set_ylabel('Drawdown' if drawdown else 'Wealth');ax.legend()
        fig.tight_layout();name='FIGURE_DRAWDOWN' if drawdown else 'FIGURE_WEALTH';fig.savefig(dest/(name+'.png'),dpi=160);fig.savefig(dest/(name+'.pdf'));plt.close(fig)
    # Both uncertainty modes must appear together, including divergent signs.
    q=intervals.loc[(intervals.family=='genuine')&(intervals.length==13)&(intervals.contrast.isin(['Bz-B','Bz-BX','BXz-BX']))]
    fig,ax=plt.subplots(figsize=(8,4))
    for offset,mode,color in [(-.12,'time_only','#1f77b4'),(.12,'joint','#ff7f0e')]:
        g=q.loc[q['mode']==mode].set_index('contrast').reindex(['Bz-B','Bz-BX','BXz-BX'])
        for i,(_,r) in enumerate(g.iterrows()):
            if pd.notna(r['low']) and pd.notna(r['high']):ax.plot([r['low'],r['high']],[i+offset]*2,color=color,label=mode if i==0 else None);ax.plot(r['point'],i+offset,'o',color=color)
    ax.set_yticks(range(3),['Bz−B','Bz−BX','BXz−BX']);ax.axvline(0,color='grey',lw=.8);ax.legend();ax.set_xlabel('Mean individual Sharpe difference; descriptive 95% intervals');fig.tight_layout()
    fig.savefig(dest/'FIGURE_UNCERTAINTY.png',dpi=160);plt.close(fig)

def write_results(root,dest,intervals,identity):
    effects=pd.read_csv(dest/'TABLE_III_ALL_PAIRED_SEED_EFFECTS.csv');p=effects.loc[effects.contrast=='Bz-B','effect'].to_numpy()
    text=['# WO-009 main SAC results and findings','', 'CORE_COMPLETE_APPENDIX_PENDING. This is retrospective revised final evaluation, 2020–2026 H1.','',
        '60 SAC training jobs and296 financial paths verified. Ten paired seeds; main policy R0_GPU own-account ensemble33k/41k/50k. No archive-only actor evaluated.','',
        f'Primary mean paired Bz−B weekly net excess Sharpe: {np.mean(p):.9g}. SD across seeds {np.std(p,ddof=1):.9g}; positive/zero/negative {sum(p>0)}/{sum(p==0)}/{sum(p<0)}.','',
        '| Contrast | Estimate | Baseline time-only95% | Joint seed/time95% |','|---|---:|---|---|']
    q=intervals.loc[(intervals.family=='genuine')&(intervals.length==13)]
    for contrast in ['Bz-B','BX-B','Bz-BX','BXz-BX','C1-Cmean','C1-C0','(Bz-B)-(C1-Cmean)','(Bz-B)-(C1-C0)']:
        g=q.loc[q.contrast==contrast].set_index('mode');t=g.loc['time_only'];j=g.loc['joint']
        def fmt(x):return f'{x:.7g}' if pd.notna(x) else 'undefined'
        text.append(f'| {contrast} | {fmt(t.point)} | [{fmt(t.low)}, {fmt(t.high)}] | [{fmt(j.low)}, {fmt(j.high)}] |')
    text += ['', 'All10 observed seed effects, descriptive mean/SD/median/range/counts and seed-only intervals are in TABLE_III, PAIRED_SEED_DISTRIBUTIONS and TABLE_II. No p-values or significance stars. Both interval modes are approximate and omit selection/HMM estimation uncertainty.','',
        'The primary placebo evidence is the equal50:50 ten-seed mixture. Five whole paired draws within each version preserve that mixture in joint/seed-only inference. The two five-seed version panels are adjacent in TABLE_II; they are not ten seeds per version.','',
        'All economic levels, benchmark outcomes, fee/band sensitivities and annual/LOYO evidence are retained. Conditional behavior uses common actual signal-time p, fixed training cutoffs and each account’s own current/proposed/executed holdings. Associations are descriptive; no causal timing/compression or general dominance claim follows automatically.','',
        'See ALL_296_PATH_METRICS, TABLE_IV/V, COST_AND_NO_ORDER_PAIRED_EFFECTS, ANNUAL_*, CONDITIONAL_*, SCORE_EXPOSURE_ASSOCIATIONS and TABLE_VI forecast labels/counts/AUC/Brier/calibration. Seed figures show dispersion rather than confidence bands. Opening/final partial groups and undefined metrics retain their documented counts.','',
        'PPO and TD3 appendix remain mandatory and pending; no automatic appendix launch. Historical WO007 CPU diagnostics and WO008 GPU development stay separate from these final results.','',
        'Traceability: immutable path manifests, PHASE1_RELEASE, RUNTIME_SEAL, report INPUT_IDENTITY and archive inventory. Content hashes are identities, not universal correctness guarantees.','']
    atomic_bytes(dest/'WO-009_MAIN_SAC_RESULTS_AND_FINDINGS.md','\n'.join(text).encode())
    save(dest/'INPUT_IDENTITY.json',identity)

def report(*,root=None,synthetic=False):
    root=OUT/'phase1' if root is None else root
    if not synthetic:
        from .release import verify_inputs
        verify_inputs(runtime=False)
    inv=core_inventory(root)
    if inv['completed_jobs']!=60 or inv['completed_paths']!=296:
        save(root/'REPORT_STATUS.json',dict(status='AWAITING_CORE_PATHS',**inv));return
    verify_complete(root/'forecast')
    identity=dict(paths=inv['manifests'],forecast=sha(root/'forecast/COMPLETE.json'),market_signals=sha(root/'MARKET_SIGNALS.csv'),
        implementation={p.name:sha(p) for p in CODE.glob('*.py')},synthetic=synthetic)
    dest=root/'reports'/object_hash(identity);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'COMPLETE.json').exists():
        verify_complete(dest)
        if not synthetic:
            shutil.copyfile(dest/'WO-009_MAIN_SAC_RESULTS_AND_FINDINGS.md',OUT/'WO-009_MAIN_SAC_RESULTS_AND_FINDINGS.md')
            archive(root,dest,identity)
        save(root/'REPORT_STATUS.json',dict(status='CORE_COMPLETE_APPENDIX_PENDING',report=str(dest),reused=True));return
    work=Work(root/'REPORT_WORK.json','saved-path postprocessing')
    try:
        arrays,rf,dates,weekly_paths,daily_paths=load_inputs(root)
        if not synthetic:
            if len(dates)!=338:raise ValueError('Expected338 complete performance weeks')
            from .readback import reproduce
            readbacks=[]
            for item in paths(1):
                check_stop();work.wall()
                if item['kind']!='published':readbacks.append(dict(path_id=item['path_id'],**reproduce(path_folder(root,item))))
            save(dest/'INDEPENDENT_METRIC_READBACK.json',readbacks)
        inference=infer(root,arrays,rf);work.wall();check_stop()
        it=interval_table(inference);csv_save(dest/'TABLE_II_ALL_INTERVALS.csv',it)
        # Wide hierarchy makes time-only baseline and joint adjacent; stratified
        # pooled mixture rows precede L13/L26 version panels.
        wide=it.pivot(index=['family','length','contrast'],columns='mode',values=['low','high','point','valid','invalid'])
        csv_save(dest/'TABLE_II_TIME_AND_JOINT_SIDE_BY_SIDE.csv',wide.reset_index())
        tables(root,dest,arrays,rf,weekly_paths,daily_paths);figures(dest,daily_paths,it);check_stop()
        write_results(root,dest,it,identity)
        complete_path(dest,identity,[p.name for p in dest.iterdir() if p.is_file() and p.name!='COMPLETE.json'])
        report_file=dest/'WO-009_MAIN_SAC_RESULTS_AND_FINDINGS.md'
        if not synthetic:
            shutil.copyfile(report_file,OUT/report_file.name)
            archive(root,dest,identity)
        save(root/'REPORT_STATUS.json',dict(status='CORE_COMPLETE_APPENDIX_PENDING',report=str(dest),reused=False,utc=utc()))
    except BaseException as e:
        append(root/'report_failures.jsonl',dict(error=repr(e),utc=utc(),traceback=__import__('traceback').format_exc()))
        save(root/'REPORT_STATUS.json',dict(status='REPORT_INTERRUPTED' if isinstance(e,Interrupted) else 'REPORT_FAILED',training_preserved=True,error=repr(e)));raise
    finally:work.close('CLOSED')

def archive(root,report_dir,identity):
    zip_path=OUT/'WO-009_MAIN_SAC_ANALYSIS_WRITING_HANDOFF.zip';record=root/'ARCHIVE_VERIFICATION.json'
    if record.exists() and zip_path.exists():
        old=read(record)
        if old.get('report_identity')==object_hash(identity) and old['sha256']==sha(zip_path):return
    files=set(report_dir.rglob('*'))|set((root/'derived/inference').rglob('*.json'))
    for item in paths(1):
        base=path_folder(root,item)
        for name in ('COMPLETE.json','METRICS.json','weekly.csv','daily_path.parquet','decisions.parquet'):files.add(base/name)
    files|=set((root/'forecast').glob('*'))|set((OUT/'inputs').rglob('*'))|set((OUT/'authority').glob('*'))
    for name in ('RUNTIME_SEAL.json','FINAL_PROTOCOL.json','PHASE1_REGISTRY.json','PHASE2_REGISTRY.json','PHASE1_RELEASE.json','QUALIFICATION.json','WRITING_IMPLEMENTATION_HANDOFF.md'):files.add(OUT/name)
    files={p for p in files if p.is_file()};manifest={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}
    save(root/'ANALYSIS_HANDOFF_INVENTORY.json',manifest);tmp=zip_path.with_suffix('.pending')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for name,digest in manifest.items():
            check_stop()
            if sha(ROOT/name)!=digest:raise ValueError('Archive input changed')
            z.write(ROOT/name,name)
        z.write(root/'ANALYSIS_HANDOFF_INVENTORY.json','ANALYSIS_HANDOFF_INVENTORY.json')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise ValueError('Archive CRC failure')
    from experiments.rl_development_20261024.common import atomic_replace
    atomic_replace(tmp,zip_path);save(root/'ARCHIVE_VERIFICATION.json',dict(sha256=sha(zip_path),files=len(manifest),bytes=zip_path.stat().st_size,CRC=True,report_identity=object_hash(identity)))
