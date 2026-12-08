"""Bounded synthetic amendments only. No real deployment, learned policy paths."""
import copy
import dataclasses
import os
import signal
import subprocess
import sys
import traceback
import uuid
from unittest.mock import patch
import torch
import numpy as np
import pandas as pd
from .common import *
from .algorithms import Learner,cpu_tree,global_rng,restore_global
from .runner import train_operation,new_loop
from .storage import commit,restore,actor_save,atomic_torch,complete_path
from experiments.rl_calibration_20261026.fixtures import SyntheticPanel
from experiments.final_pre_campaign_20261027.preflight import equal

def snapshots(work,child=False):
    c=engineering_config(capacity=16,max_cycles=20,checkpoint_counts=(0,5,8,12,20));panel=SyntheticPanel();dest=OUT/'qualification/archive_resume';dest.mkdir(exist_ok=True)
    identity=dict(fixture='WO009 archive/resume',config=c.dictionary());a=Learner(47,c);env=panel.environment('BXz',47,c.chunk);obs=env.reset();loop=new_loop()
    if child:
        obs,loop=restore(dest,identity,a,env)
        for _ in range(11):
            obs,_=train_operation(a,env,obs,loop,work)
            if a.cycles in c.checkpoint_counts:actor_save(dest,a,a.cycles,identity)
        expected=torch.load(dest/'EXPECTED.pt',map_location='cpu',weights_only=False)
        equal(expected,dict(learner=a.state(),env=env.state(),obs=obs));return dict(exact_fresh_process=True,wrapped_replay=True,all_rng=True,archive_on_off_equal=True)
    # Baseline without archives.
    initial_rng=global_rng()
    for _ in range(28):obs,_=train_operation(a,env,obs,loop,work)
    expected=dict(learner=a.state(),env=env.state(),obs=obs);atomic_torch(dest/'EXPECTED.pt',expected)
    a=Learner(47,c);env=panel.environment('BXz',47,c.chunk);obs=env.reset();loop=new_loop();restore_global(initial_rng)
    before=global_rng();file=actor_save(dest,a,0,identity);equal(before,global_rng());digest=sha(file);actor_save(dest,a,0,identity);assert sha(file)==digest
    try:actor_save(dest,a,0,dict(fixture='wrong'))
    except ValueError:pass
    else:raise AssertionError('Conflicting actor overwritten')
    t=time.perf_counter();bytes_written=file.stat().st_size
    for _ in range(17):
        obs,_=train_operation(a,env,obs,loop,work)
        if a.cycles in c.checkpoint_counts:
            before=a.state();f=actor_save(dest,a,a.cycles,identity);equal(before,a.state());bytes_written+=f.stat().st_size
    commit(dest,identity,a,env,obs,loop);pointer=read(dest/'LATEST.json')
    try:commit(dest,identity,a,env,obs,loop,fault=True)
    except Interrupted:pass
    assert read(dest/'LATEST.json')==pointer
    return dict(archive_bytes_measured=bytes_written,training_plus_archive_seconds=time.perf_counter()-t,
        duplicate_save_unchanged=True,conflict_rejected=True,atomic_pointer_fault_retains_previous=True)

def runner_stop(work):
    from . import runner,common
    c=engineering_config(max_cycles=8,capacity=16,checkpoint_counts=(0,3,8));panel=SyntheticPanel();dest=OUT/'qualification'/('cooperative_runner_'+work.name)
    job=dict(seed=47,arm='BXz',job_id='synthetic_stop',algorithm='SAC');install_handler();original=runner.train_operation;count=[0]
    def signal_after(*args,**kwargs):
        out=original(*args,**kwargs);count[0]+=1
        if count[0]==11:signal.raise_signal(signal.SIGINT)
        return out
    with patch.object(runner,'train_operation',signal_after):
        try:runner.run_job(panel,job,c,dest,work,resume=True)
        except Interrupted:pass
        else:raise AssertionError('SIGINT did not stop training')
    assert read(dest/'JOB_STATUS.json')['status']=='INTERRUPTED';p=read(dest/'LATEST.json');assert p['transitions']==11 and p['cycles']==3
    install_handler();runner.run_job(panel,job,c,dest,work,resume=True)
    assert read(dest/'TRAINING_COMPLETE.json')['cycles']==8
    # Emulate an abrupt exit between training summary and final commit marker.
    import shutil
    shutil.copyfile(dest/'TRAINING_MANIFEST.json',dest/'manifest_before_injected_gap.json');(dest/'TRAINING_MANIFEST.json').unlink()
    before=(work.t,work.o);runner.run_job(panel,job,c,dest,work,resume=True)
    assert (work.t,work.o)==before and (dest/'TRAINING_MANIFEST.json').exists()
    return dict(real_SIGINT=True,safe_boundary=True,counters_retained=True,completed_after_resume=True,finalization_gap_recovers_without_training=True)

def conventional_stop(work):
    from . import conventional
    panel=SyntheticPanel();panel.p_high=np.full(len(panel.dates),.5)
    prepared=dict(rolling={d:np.eye(13)*.002 for d in panel.dates[panel.valid]},means=np.zeros((2,13)),covs=np.array([np.eye(13)*.001,np.eye(13)*.004]),pbar=.5,target=.008)
    root=OUT/'qualification'/('conventional_'+work.name);original=conventional.daily_close;count=[0]
    def counted(*args,**kwargs):work.before(daily=1);return original(*args,**kwargs)
    install_handler()
    with patch.object(conventional,'daily_close',counted):baseline=conventional.run_path(panel,prepared,'C1',root/'baseline',start='2014-01-01',end='2018-12-31',work=work)
    def stopping(*args,**kwargs):
        result=counted(*args,**kwargs);count[0]+=1
        if count[0]==7:signal.raise_signal(signal.SIGINT)
        return result
    with patch.object(conventional,'daily_close',stopping):
        try:conventional.run_path(panel,prepared,'C1',root/'resumed',start='2014-01-01',end='2018-12-31',work=work)
        except Interrupted:pass
        else:raise AssertionError('Conventional evaluator ignored stop')
    install_handler()
    with patch.object(conventional,'daily_close',counted):result=conventional.run_path(panel,prepared,'C1',root/'resumed',start='2014-01-01',end='2018-12-31',work=work)
    equal(baseline,result);pd.testing.assert_frame_equal(pd.read_parquet(root/'baseline/daily_path.parquet'),pd.read_parquet(root/'resumed/daily_path.parquet'))
    return dict(conventional_pending_and_previous_target_recovery_exact=True,daily_ledger_steps=44)

def evaluation_stop(work):
    from . import evaluation,common
    from .storage import load_progress
    panel=SyntheticPanel();a=Learner(47,engineering_config());state=cpu_tree(a.actor.state_dict());root=OUT/'qualification/evaluation'
    original=evaluation.daily_close;calls=[0]
    def counted(*args,**kwargs):
        work.before(daily=1);return original(*args,**kwargs)
    install_handler()
    with patch.object(evaluation,'daily_close',counted):
        baseline=evaluation.evaluate(panel,[state],'BXz',root/'baseline',dict(fixture='baseline'),engineering=True,work=work)
    def stopping(*args,**kwargs):
        out=counted(*args,**kwargs);calls[0]+=1
        if calls[0]==7:signal.raise_signal(signal.SIGINT)
        return out
    with patch.object(evaluation,'daily_close',stopping):
        try:evaluation.evaluate(panel,[state],'BXz',root/'resumed',dict(fixture='resumed'),engineering=True,work=work)
        except Interrupted:pass
        else:raise AssertionError('Evaluator ignored SIGINT')
    s=load_progress(root/'resumed',dict(fixture='resumed'));assert s['cursor']==7 and s['pending'] is not None
    install_handler()
    with patch.object(evaluation,'daily_close',counted):
        result=evaluation.evaluate(panel,[state],'BXz',root/'resumed',dict(fixture='resumed'),engineering=True,work=work)
    equal(baseline,result);pd.testing.assert_frame_equal(pd.read_parquet(root/'baseline/daily_path.parquet'),pd.read_parquet(root/'resumed/daily_path.parquet'))
    return dict(pending_order_retained=True,exact_daily_and_metrics=True,daily_ledger_operations=44)

def static_checks(work):
    from .registry import check_arithmetic
    from .release import phase_predicate
    from .inference import indices,level_vectors,vector_levels,effects,bootstrap_mode,sharpe_axis
    from .behavior import groups,records,summarize
    base=dict(selected_complete=True,source_ok=True,model_ok=True,config_ok=True,qualified=True,diagnostics_complete=48,authority_ok=True,seal_ok=True)
    assert phase_predicate(**base)
    for key in base:
        bad=dict(base);bad[key]=47 if key=='diagnostics_complete' else False
        try:phase_predicate(**bad)
        except ValueError:pass
        else:raise AssertionError('Gate accepted '+key)
    rng=np.random.default_rng(47);rf=rng.normal(.0003,.0001,40);returns={a:rng.normal(.002,.02,(10,40)) for a in ARMS+('Bp','BXp')};returns.update(C0=rng.normal(.002,.018,40),C1=rng.normal(.002,.017,40),Cmean=rng.normal(.002,.015,40))
    for mode in ('joint','time_only','seed_only'):
        ix=list(indices(40,10,31,13,mode));v=effects(vector_levels(returns,rf,np.stack([x[0] for x in ix]),np.stack([x[1] for x in ix])))
        for i,(ti,si) in enumerate(ix):
            scalar=effects(level_vectors(returns,rf,ti,si))
            for key in scalar:np.testing.assert_allclose(v[key][i],scalar[key],rtol=1e-11,atol=1e-11)
    primary=effects(level_vectors(returns,rf,np.arange(40),np.arange(10)))['Bz-B']
    wrong=sharpe_axis(returns['Bz'].mean(0)-rf)-sharpe_axis(returns['B'].mean(0)-rf);assert abs(primary-wrong)>1e-3
    strata=[13,26]*5
    for _,si in indices(40,10,37,13,'joint',strata):assert sum(np.asarray(strata)[si]==13)==5 and sum(np.asarray(strata)[si]==26)==5
    zero=bootstrap_mode(dict(B=np.zeros((10,40)),Bz=np.zeros((10,40))),np.zeros(40),mode='joint',reps=12)
    assert zero['intervals']['Bz-B']['invalid']==12
    q=[.2,.8];assert groups(.2,q)==('low','low') and groups(.5,q)==('low','middle') and groups(.8,q)==('high','middle') and groups(.9,q)==('high','high')
    # Common actual p even when the saved masked z coordinate is zero.
    daily=pd.read_parquet(OUT/'qualification/evaluation/baseline/daily_path.parquet');dec=pd.read_parquet(OUT/'qualification/evaluation/baseline/decisions.parquet');dec['z']=0.
    market=pd.DataFrame(dict(signal=pd.to_datetime(dec.signal),p_high=np.resize([.2,.5,.8,.9],len(dec))))
    definition=read(OUT/'inputs/GROUPING.json');definition['p_terciles']=q
    rows,assoc,ints,edge=records(daily,dec,market,definition);assert set(rows.p_high)==set(market.p_high)
    for r in ints.loc[ints.complete].itertuples():
        assert r.return_first>r.signal and r.return_last==r.next_signal
        d=daily.loc[(pd.to_datetime(daily.date)>r.signal)&(pd.to_datetime(daily.date)<=r.next_signal)]
        np.testing.assert_allclose(r.net_return,(1+d.net_return).prod()-1,atol=1e-14)
    summary=summarize(rows,ints);assert all('no annualization' in r['interval_return_units'] for r in summary)
    return dict(arithmetic=check_arithmetic(),phase1_accepts_appendix_pending=True,all8_bad_gate_conditions_rejected=True,
        vector_scalar_same_indices=True,mean_individual_estimand=True,stratified_five_five=True,invalid_draws_retained=True,
        common_actual_p_and_boundary_rules=True,subsequent_interval_alignment=True,training_reproduction=read(OUT/'inputs/TRAINING_REPRODUCTION.json'))

def chain_checks(work):
    from . import campaign,diagnostics,release,final_data,reporting
    fixture=OUT/'qualification/chain';fixture.mkdir(exist_ok=True);calls=[]
    def stop_diagnostics(resources):calls.append('diagnostics');raise Interrupted('synthetic chain stop')
    with (patch.object(campaign,'OUT',fixture),patch.object(release,'verify_inputs'),patch.object(release,'bind_phase1',side_effect=lambda:calls.append('release')),
         patch.object(diagnostics,'run',side_effect=stop_diagnostics),patch.object(final_data,'FinalPanel',side_effect=AssertionError('Deployment after stop'))):
        campaign.sequence(resume=True)
    assert calls==['diagnostics'] and read(fixture/'sequence/STATUS.json')['status']=='INTERRUPTED'
    calls=[]
    from types import SimpleNamespace
    fake=SimpleNamespace(dates=pd.DatetimeIndex(['2014-01-03']),valid=np.array([True]),p_high=np.array([.4]),z=np.array([0.]),signature='synthetic')
    def bind():calls.append('release');save(fixture/'PHASE1_RELEASE.json',dict(synthetic=True))
    def done_report():calls.append('report');save(fixture/'phase1/REPORT_STATUS.json',dict(status='CORE_COMPLETE_APPENDIX_PENDING'))
    with (patch.object(campaign,'OUT',fixture),patch.object(release,'verify_inputs'),patch.object(release,'bind_phase1',side_effect=bind),
          patch.object(diagnostics,'run',side_effect=lambda _:calls.append('diagnostics')),patch.object(final_data,'FinalPanel',return_value=fake),
          patch.object(campaign,'run_main',side_effect=lambda *a,**kw:calls.append('main')),patch.object(reporting,'report',side_effect=done_report)):
        campaign.sequence(resume=True)
    assert calls==['diagnostics','release','main','report'] and read(fixture/'sequence/STATUS.json')['status']=='CORE_COMPLETE_APPENDIX_PENDING'
    # Import/call graph guards: no appendix reference in the Phase1 chain.
    import ast
    tree=ast.parse((CODE/'campaign.py').read_text())
    assert not any(isinstance(n,ast.ImportFrom) and n.module and 'appendix' in n.module for n in ast.walk(tree))
    return dict(interrupted_diagnostics_does_not_release_or_deploy=True,phase1_does_not_dispatch_appendix=True,successful_synthetic_chain_accepts_appendix_pending=True)

def report_fixture(work):
    from . import reporting
    from .registry import paths,path_folder,jobs
    from .calendar_metrics import sessions,weekly,metrics
    from .forecast import dated_events,metrics as forecast_metrics
    from .inference import uncertainty
    root=OUT/'qualification/synthetic_complete_core';root.mkdir(exist_ok=True)
    dates=sessions('2014-01-02','2014-03-31');signals=dates[dates.weekday==4];rng=np.random.default_rng(901)
    market=pd.DataFrame(dict(signal=signals,p_high=np.linspace(0,1,len(signals)),z=np.linspace(-1,1,len(signals))))
    csv_save(root/'MARKET_SIGNALS.csv',market)
    for job in jobs(1):
        d=root/'jobs'/job['job_id'];d.mkdir(parents=True,exist_ok=True)
        ident=dict(synthetic_fixture=True,job=job);save(d/'IDENTITY.json',ident);save(d/'TRAINING_COMPLETE.json',dict(identity=ident,cycles=50000))
        save(d/'TRAINING_MANIFEST.json',dict(identity=ident,files={'TRAINING_COMPLETE.json':sha(d/'TRAINING_COMPLETE.json')}))
        complete_path(d,ident,('IDENTITY.json','TRAINING_COMPLETE.json','TRAINING_MANIFEST.json'))
    # Saved-file/report fixtures only: no environment, actor or daily_close call.
    for item in paths(1):
        work.wall()
        dest=path_folder(root,item);dest.mkdir(parents=True,exist_ok=True)
        h=np.tile(np.r_[np.full(13,.5/13),.5],(len(dates),1));net=rng.normal(.0004,.005,len(dates));rf=np.linspace(.00005,.00015,len(dates))
        daily=pd.DataFrame(dict(date=dates,net_return=net,RF=rf,wealth=np.cumprod(1+net),holdings=list(h),executed_order=dates.weekday==0,
            turnover_weight_distance=.001,fee_fraction_pretrade_wealth=.000001,fee_dollars=.000001))
        w=weekly(daily);save(dest/'METRICS.json',metrics(daily,w));daily.to_parquet(dest/'daily_path.parquet',index=False);csv_save(dest/'weekly.csv',w)
        decisions=[]
        for s in signals:
            i=dates.searchsorted(s,side='right');ex=dates[i] if i<len(dates) else None
            decisions.append(dict(signal=s,execution_close=ex,current_holdings=h[0].tolist(),z=0.,proposed_effective_target=h[0].tolist(),skipped_no_order=False,expired=ex is None))
        pd.DataFrame(decisions).to_parquet(dest/'decisions.parquet',index=False)
        complete_path(dest,dict(synthetic_fixture=True,path=item['path_id']),('METRICS.json','daily_path.parquet','weekly.csv','decisions.parquet'))
    forecast=root/'forecast';forecast.mkdir(exist_ok=True);f=pd.DataFrame(dict(market_excess_return=rng.normal(0,.025,len(dates))),index=dates)
    events,excluded=dated_events(f,signals,market.p_high,read(PARENT/'final_hmm/EVENT_MAP.json'));events['z']=0.
    csv_save(forecast/'DATED_EVENTS.csv',events);save(forecast/'EDGE_EXCLUSIONS.json',excluded)
    save(forecast/'METRICS.json',forecast_metrics(events,.2,reps=16));csv_save(forecast/'STATE_GROUPS.csv',events.groupby('high_state').agg(n=('event','size'),events=('event','sum'),next_rv_mean=('next_rv','mean')).reset_index())
    complete_path(forecast,dict(synthetic_fixture=True),('DATED_EVENTS.csv','EDGE_EXCLUSIONS.json','METRICS.json','STATE_GROUPS.csv'))
    def small_uncertainty(*args,**kw):return uncertainty(*args,**{**kw,'reps':16})
    with (patch.object(reporting,'uncertainty',small_uncertainty),patch('experiments.final_study_20261028.algorithms.Learner',side_effect=AssertionError('Report constructed learner')),
          patch('experiments.final_study_20261028.evaluation.evaluate',side_effect=AssertionError('Report called evaluator')),
          patch('experiments.final_study_20261028.final_data.FinalPanel',side_effect=AssertionError('Report constructed panel'))):
        reporting.report(root=root,synthetic=True)
        first=read(root/'REPORT_STATUS.json');reporting.report(root=root,synthetic=True)
        assert read(root/'REPORT_STATUS.json')['reused']
    dest=pathlib.Path(first['report']);assert len(pd.read_csv(dest/'ALL_296_PATH_METRICS.csv'))==296
    observed=pd.read_csv(dest/'TABLE_III_ALL_PAIRED_SEED_EFFECTS.csv');assert (observed.contrast=='C1-Cmean').sum()==1
    for name in ('TABLE_I_INFORMATION_AND_CONSTRAINTS.csv','TABLE_II_ALL_INTERVALS.csv','TABLE_III_ALL_PAIRED_SEED_EFFECTS.csv',
        'TABLE_IV_ALL_POLICY_LEVELS.csv','TABLE_V_BENCHMARK_LEVELS.csv','TABLE_VI_METRICS.json','CONDITIONAL_BEHAVIOR.csv','FIGURE_WEALTH.png','FIGURE_DRAWDOWN.pdf','FIGURE_UNCERTAINTY.png'):
        assert (dest/name).exists(),name
    return dict(complete_core_with_appendix_pending=True,paths=296,no_learner_or_panel_or_evaluator=True,
        report_recovery_reuses_immutable_files=True,synthetic_reps_override=16,production_reps_unchanged=10000,artifacts=len(list(dest.iterdir())))

def run_case(case):
    work=EngineeringMeter(case+'_'+uuid.uuid4().hex[:8]);folder=OUT/'qualification';name=work.name
    try:
        result={'archive-stage':lambda:snapshots(work),'archive-child':lambda:snapshots(work,True),
            'runner-stop':lambda:runner_stop(work),'evaluation-stop':lambda:evaluation_stop(work),'conventional-stop':lambda:conventional_stop(work),'static':lambda:static_checks(work),
            'chain':lambda:chain_checks(work),'report':lambda:report_fixture(work)}[case]()
        import inspect,hashlib
        fn={'archive-stage':snapshots,'archive-child':snapshots,'runner-stop':runner_stop,'evaluation-stop':evaluation_stop,'conventional-stop':conventional_stop,
            'static':static_checks,'chain':chain_checks,'report':report_fixture}[case]
        deps={'runner-stop':['runner.py','common.py','storage.py','algorithms.py'],
              'conventional-stop':['conventional.py','storage.py','calendar_metrics.py'],
              'static':['inference.py','behavior.py','registry.py','release.py'],
              'chain':['campaign.py','release.py','diagnostics.py'],
              'report':['reporting.py','inference.py','behavior.py','forecast.py','calendar_metrics.py','registry.py']}.get(case,[])
        certificate=dict(function=hashlib.sha256(inspect.getsource(fn).encode()).hexdigest(),files={n:sha(CODE/n) for n in deps})
        save(folder/(name+'.json'),dict(passed=True,result=result,certificate=certificate));work.close('PASS');return name
    except BaseException as e:
        save(folder/(name+'.json'),dict(passed=False,error=repr(e),traceback=traceback.format_exc()));work.close('FAILED');raise

def run():
    folder=OUT/'qualification';folder.mkdir(exist_ok=True);passed=[]
    for case in ('archive-stage','archive-child','runner-stop','evaluation-stop','conventional-stop','static','chain','report'):
        successful=[p for p in folder.glob(case+'_*.json') if read(p).get('passed')]
        if successful:
            # Reuse completed bounded checks when their executed function and
            # relevant numerical/recovery dependencies remain byte-identical.
            baseline=read(folder/'SOURCE_AT_INITIAL_CHECKS.json')
            import inspect,hashlib
            fn={'archive-stage':snapshots,'archive-child':snapshots,'runner-stop':runner_stop,'evaluation-stop':evaluation_stop,'conventional-stop':conventional_stop,
                'static':static_checks,'chain':chain_checks,'report':report_fixture}[case]
            cert=read(max(successful,key=lambda p:p.stat().st_mtime)).get('certificate')
            if cert:
                stale=cert['function']!=hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() or any(sha(CODE/n)!=d for n,d in cert['files'].items())
                if stale and case in ('static','chain','report'):
                    successful=[]
                elif stale:raise ValueError('Fixture dependency changed: '+case+'; targeted rerun required')
                else:passed.append(case);continue
            if not successful:pass
            elif hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()!=baseline['qualification_functions'][fn.__name__]:
                raise ValueError('Reused fixture function changed: '+case)
            elif not cert:
                relevant=['common.py','storage.py','runner.py','algorithms.py'] if case.startswith('archive') or case=='runner-stop' else ['common.py','evaluation.py','storage.py','calendar_metrics.py'] if case=='evaluation-stop' else []
                if not relevant:raise ValueError('Uncertified reuse of fixed-file checks')
                for name in relevant:
                    if sha(CODE/name)==baseline['files'][name]:continue
                    if name=='runner.py' and case.startswith('archive'):
                        old=folder/'INITIAL_RUNNER_SOURCE.py.txt'
                        assert sha(old)==baseline['files']['runner.py']
                        import ast
                        def bodies(file):
                            text=file.read_text();lines=text.splitlines(keepends=True)
                            return {n.name:''.join(lines[n.lineno-1:n.end_lineno]) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
                        a=bodies(old);b=bodies(CODE/name)
                        assert a['train_operation']==b['train_operation'] and a['new_loop']==b['new_loop'];continue
                    raise ValueError('Reused fixture dependency changed: '+name)
                passed.append(case);continue
        logfile=folder/(case+'_'+uuid.uuid4().hex[:8]+'.log')
        t=time.perf_counter()
        with logfile.open('w',encoding='utf-8') as f:
            meters=read(folder/'WORK.json')['sessions'];spent=sum(s['seconds'] for s in meters)+300
            if spent>=900:raise RuntimeError('Engineering cap exhausted; no extension')
            r=subprocess.run([sys.executable,'-B','-m',__package__+'.qualification',case],stdout=f,stderr=subprocess.STDOUT,creationflags=0x08000000,timeout=900-spent)
        append(folder/'PROCESS_TIME.jsonl',dict(case=case,seconds=time.perf_counter()-t,returncode=r.returncode,utc=utc()))
        if r.returncode:raise RuntimeError('Qualification failed; preserved '+str(logfile))
        passed.append(case)
    from .prepare import code_identity
    work=read(folder/'WORK.json');save(OUT/'QUALIFICATION.json',dict(passed=True,code_hash=object_hash(code_identity()),cases=passed,
        new_engineering_work=work,substantive_jobs=0,real_data_learned_evaluations=0,future_outcomes=0,
        tests={p.name:sha(p) for p in folder.glob('*.json') if p.name!='WORK.json'}))

if __name__=='__main__':print(run_case(sys.argv[1]),flush=True)
