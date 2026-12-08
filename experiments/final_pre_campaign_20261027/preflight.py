import copy
import dataclasses
import json
import pathlib
import subprocess
import sys
import time
import traceback
import torch
import numpy as np
import pandas as pd
from .common import *
from .algorithms import Learner,Actor,Replay,gae,global_rng,restore_global,cpu_tree,backend
from .runner import train_operation,new_loop,empty_buffer
from .storage import commit,restore,atomic_torch
from experiments.rl_calibration_20261026.fixtures import SyntheticPanel

def equal(a,b,path='root',skip_timing=True):
    if isinstance(a,torch.Tensor):
        if not torch.equal(a.cpu(),b.cpu()):raise AssertionError('Tensor mismatch '+path)
    elif isinstance(a,np.ndarray):
        if not np.array_equal(a,b,equal_nan=True):raise AssertionError('Array mismatch '+path)
    elif isinstance(a,dict):
        if set(a)!=set(b):raise AssertionError('Keys '+path)
        for k in a:
            if skip_timing and k=='timing':continue
            equal(a[k],b[k],path+'.'+str(k),skip_timing)
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,path+f'[{i}]',skip_timing)
    else:
        if a!=b:raise AssertionError(f'{path}: {a!r} != {b!r}')

def attempt(name,fn):
    dest=OUT/'preflight';dest.mkdir(parents=True,exist_ok=True)
    result=dest/(name+'.json')
    if result.exists():raise RuntimeError('Retain attempts; use a new named technical amendment')
    work=Work(dest/'WORK.json',name,engineering=True)
    try:
        r=fn(work);save(result,dict(passed=True,result=r));work.close('PASS');return r
    except BaseException as e:
        work.close('FAILED');save(result,dict(passed=False,error=repr(e),traceback=traceback.format_exc()));raise

def interfaces(work):
    from .evaluation import no_order,target_from_actions,evaluate
    from .calendar_metrics import sessions,weekly,metrics
    from .inference import surrogate,bootstrap,stage1_metrics
    from .resources import Resources
    from experiments.foundation_revision_20261024.accounting import daily_close,action_to_holdings
    from experiments.foundation_revision_20261024.contracts import observation
    from .storage import actor_save
    backend('cuda:0');torch.cuda.synchronize()
    checks={}
    a=Actor(60,13);a.to('cuda:0')
    z=torch.tensor([[1000.]*12+[1000.],[-1000.]*13],device='cuda:0');ac,ld=a.transform(z)
    assert bool(torch.isfinite(ld).all()) and bool(torch.isfinite(ac).all());checks['extreme_density']=True
    x=torch.tensor(np.random.default_rng(4).normal(size=(8,60)),dtype=torch.float32);eps=torch.tensor(np.random.default_rng(5).normal(size=(8,13)),dtype=torch.float32)
    cpu=Actor(60,13);cpu.load_state_dict(cpu_tree(a.state_dict()))
    act,z,lp=cpu.from_shock(x,eps);gpu_ac,gpu_z,gpu_lp=a.from_shock(x.cuda(),eps.cuda())
    np.testing.assert_allclose(act.detach(),gpu_ac.detach().cpu(),rtol=2e-5,atol=2e-6)
    np.testing.assert_allclose(lp.detach(),gpu_lp.detach().cpu(),rtol=2e-5,atol=2e-5)
    np.testing.assert_allclose(cpu.log_prob(x,z).detach(),lp.detach(),atol=2e-5,rtol=2e-5)
    loss=act.square().mean()+lp.mean()*.001;gloss=gpu_ac.square().mean()+gpu_lp.mean()*.001
    loss.backward();gloss.backward();errors=[]
    for p,q in zip(cpu.parameters(),a.parameters()):
        np.testing.assert_allclose(p.grad,q.grad.cpu(),rtol=2e-4,atol=3e-6);errors.append(float(abs(p.grad-q.grad.cpu()).max()))
    checks['forward_density_loss_gradient_parity']=dict(max_gradient_abs_error=max(errors),forward_atol=2e-6,logp_atol=2e-5,gradient_atol=3e-6,gradient_rtol=2e-4)
    c=engineering_config();ref=Learner(47,c);l2=Learner(47,dataclasses.replace(c,recipe='R0_L2_GPU'))
    for n in ref.network_names:equal(cpu_tree(getattr(ref,n).state_dict()),cpu_tree(getattr(l2,n).state_dict()))
    assert all(g['weight_decay']==1e-4 and not g['decoupled_weight_decay'] for opt in (l2.actor_opt,l2.critic_opt) for g in opt.param_groups)
    assert all(g['weight_decay']==0 for g in l2.alpha_opt.param_groups);checks['paired_initialization_coupled_L2_all_biases']=True
    r=Replay(105000,11);assert r.arrays['obs'].shape==(105000,60);checks['production_replay_bytes']=sum(v.nbytes for v in r.arrays.values());del r
    for arm in ARMS:
        o=observation(np.ones(17),np.ones(17)*2,3.,np.r_[np.zeros(13),1.],arm)
        assert bool(o[17:34].any())==('X' in arm) and bool(o[45])==arm.endswith('z');assert (o[34:45]==0).all()
    checks['all_arm_masks_capacity']=True
    adv,ret=gae([1.,2.],[.2,.3],[.7,.8],[False,False],[True,False])
    assert abs(adv[0]-(1+.99*.7-.2))<1e-12
    adv2,_=gae([1.],[.2],[.7],[True],[False]);assert abs(adv2[0]-.8)<1e-12;checks['GAE_truncation_bootstrap_and_recursion_stop']=True
    h=np.r_[np.full(13,.5/13),.5];target=h.copy();target[0]+=.001;target[-1]-=.001
    assert no_order(target,h,.02)
    moved,w,ledger=daily_close(h,1.,np.r_[.1,np.zeros(12)],0.,target=None)
    substituted,sw,sledger=daily_close(h,1.,np.r_[.1,np.zeros(12)],0.,target=h)
    assert ledger['fee_dollars']==0 and sledger['fee_dollars']>0 and not np.array_equal(moved,substituted)
    checks['true_no_order_nonzero_drift']=True
    actions=[np.r_[np.full(13,1/13),.8],np.r_[np.eye(13)[0],.2]]
    np.testing.assert_allclose(target_from_actions(actions),np.mean([action_to_holdings(x) for x in actions],0))
    np.testing.assert_allclose(target_from_actions([actions[0]]),target_from_actions([actions[0]]*3));checks['effective_weight_ensemble']=True
    panel=SyntheticPanel();states=[cpu_tree(cpu.state_dict())]
    before=ref.state();base=OUT/'preflight/interfaces_evaluation'
    _,_,_=None,None,None
    m=evaluate(panel,states,'Bz',base/'single',{'fixture':'single'},engineering=True,work=work)
    md=evaluate(panel,states*2,'Bz',base/'duplicate',{'fixture':'duplicate'},engineering=True,work=work)
    equal(m,md);equal(before,ref.state());checks['evaluation_isolation_and_duplicate_own_ledger']=True
    library=np.arange(40,dtype=float);s,idx=surrogate(library,100,47);s2,idx2=surrogate(library,100,47)
    assert np.array_equal(s,s2) and idx.min()>=0 and idx.max()<40 and not np.array_equal(s,surrogate(library,100,59)[0])
    assert np.array_equal(s[:60],surrogate(library,60,47)[0]);checks['placebo_prefix_independence_no_future_argument']=True
    rng=np.random.default_rng(19);returns=rng.normal(.002,.02,(3,50));rf=np.full(50,.0001)
    bs=bootstrap(dict(B=returns,Bz=returns.copy()),rf,reps=120,length=13)
    assert bs['point']['Bz-B']==0
    for mode in bs['intervals'].values():assert mode['Bz-B']['low']==mode['Bz-B']['high']==0
    const=bootstrap(dict(B=np.zeros((3,30)),Bz=np.zeros((3,30))),np.zeros(30),reps=20)
    assert all(v==20 for v in const['invalid_draws'].values());checks['paired_null_and_undefined_bootstrap']=True
    dates=sessions('2026-06-22','2026-06-30');d=pd.DataFrame(dict(date=dates,net_return=.001,RF=.0001))
    w=weekly(d);assert w.complete.tolist()==[True,False]
    full=sessions('2026-06-22','2026-06-26');assert weekly(d.iloc[:5],full).complete.tolist()==[True];checks['true_complete_endpoint_and_partial_week']=True
    rdict=dict(telemetry='AVAILABLE',temperature=83,gpu_free=3*1024**3,gpu_allocated=1000000,host_available=4*1024**3,disk_free=20*1024**3)
    assert Resources.pressure(rdict);rdict['temperature']=71;assert not Resources.pressure(rdict,cooling=True)
    checks['resource_pause_thresholds']=True
    save(OUT/'preflight/INTERFACE_CHECKS.json',checks)
    return checks

def smoke(work,algorithm,arm,device='cuda:0',real=False,cycles=16):
    from experiments.rl_calibration_20261026.environment import Panel
    panel=Panel() if real else SyntheticPanel()
    c=engineering_config(algorithm,device,max_cycles=cycles,capacity=16 if not real else 256,batch_size=256 if real else 16)
    a=Learner(47,c);env=panel.environment(arm,47,c.chunk);obs=env.reset();loop=new_loop()
    torch.cuda.synchronize() if device.startswith('cuda') else None
    t=time.perf_counter();warm=None;warm_clock=None
    while (loop['rollouts']<c.rollouts if algorithm=='PPO' else a.cycles<c.max_cycles):
        obs,_=train_operation(a,env,obs,loop,work)
        if a.cycles==20 and warm is None:
            if device.startswith('cuda'):torch.cuda.synchronize()
            warm=copy.deepcopy(loop['timing']);warm_clock=time.perf_counter()
    if device.startswith('cuda'):torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    assert a.optimizer_steps>0 and loop['transitions']>0
    if a.replay:assert a.replay.size==min(c.capacity,loop['transitions'])
    assert all(p.device.type==('cuda' if device.startswith('cuda') else 'cpu') for n in a.network_names for p in getattr(a,n).parameters())
    optional=a.actor.trunk[0].weight[:,17:46].detach().cpu().numpy()
    if arm in ('BX','BXz'):assert np.any(optional[:,:17]!=0)
    if arm in ('Bz','BXz'):assert np.any(optional[:,28]!=0)
    if algorithm=='TD3':assert a.actor_steps==a.cycles//2
    result=dict(algorithm=algorithm,arm=arm,device=device,real_training_only=real,seconds=elapsed,batch_size=c.batch_size,
        transitions=loop['transitions'],cycles=a.cycles,optimizer_steps=a.optimizer_steps,actor_steps=a.actor_steps,
        timing=loop['timing'],last=a.last,cuda_allocated=torch.cuda.max_memory_allocated(0) if device.startswith('cuda') else 0,
        steady_after20_cycles=dict(seconds=time.perf_counter()-warm_clock,cycles=a.cycles-20,
            environment=loop['timing']['environment']-warm['environment'],optimization=loop['timing']['optimization']-warm['optimization']) if warm else None)
    return result

def resume_stage(work,algorithm,deep=False):
    c=engineering_config(algorithm,capacity=16);panel=SyntheticPanel();dest=OUT/'preflight'/('resume_'+algorithm+('_deep' if deep else ''));dest.mkdir(exist_ok=True)
    env=panel.environment('BXz',47,c.chunk);a=Learner(47,c);obs=env.reset();loop=new_loop();rng=global_rng()
    for _ in range(18 if deep else 11):obs,_=train_operation(a,env,obs,loop,work)
    ident=dict(fixture=algorithm,config=c.dictionary());commit(dest,ident,a,env,obs,loop)
    old=read(dest/'LATEST.json')
    try:commit(dest,ident,a,env,obs,loop,fault=True)
    except Interrupted:pass
    assert read(dest/'LATEST.json')==old and sha(dest/old['path'])==old['sha256']
    for _ in range(9):obs,_=train_operation(a,env,obs,loop,work)
    atomic_torch(dest/'EXPECTED.pt',dict(learner=a.state(),env=env.state(),obs=obs,loop=loop))
    return dict(folder=str(dest),config=c.dictionary(),state_at_split=old)

def resume_child(work,algorithm,deep=False):
    c=engineering_config(algorithm,capacity=16);panel=SyntheticPanel();dest=OUT/'preflight'/('resume_'+algorithm+('_deep' if deep else ''))
    env=panel.environment('BXz',47,c.chunk);a=Learner(47,c);obs,loop=restore(dest,dict(fixture=algorithm,config=c.dictionary()),a,env)
    for _ in range(9):obs,_=train_operation(a,env,obs,loop,work)
    expected=torch.load(dest/'EXPECTED.pt',map_location='cpu',weights_only=False)
    equal(expected,dict(learner=a.state(),env=env.state(),obs=obs,loop=loop))
    return dict(exact_fresh_process=True,algorithm=algorithm,replay_wrap=c.algorithm!='PPO',partial_rollout=c.algorithm=='PPO',all_global_and_stream_RNG=True)

def run_case(case,algorithm=None,arm=None,device='cuda:0',real=False,cycles=16):
    if case=='interfaces':return attempt('interfaces',interfaces)
    if case=='smoke':return attempt(f'smoke_v2_{algorithm}_{arm}_{device.replace(":","_")}_{"real_batch256" if real else "synthetic"}_{cycles}',lambda w:smoke(w,algorithm,arm,device,real,cycles))
    if case=='resume-stage':return attempt('resume_stage_'+algorithm,lambda w:resume_stage(w,algorithm))
    if case=='resume-child':return attempt('resume_child_'+algorithm,lambda w:resume_child(w,algorithm))
    if case=='resume-stage-deep':return attempt('resume_stage_deep_'+algorithm,lambda w:resume_stage(w,algorithm,True))
    if case=='resume-child-deep':return attempt('resume_child_deep_'+algorithm,lambda w:resume_child(w,algorithm,True))
    if case=='teacher':return attempt('teacher_constant_head',teacher)
    if case=='closure':return attempt('dispatcher_and_reporting_closure',closure)
    if case=='final':return attempt('final_qualification',final_qualification)
    raise ValueError(case)

def teacher(work):
    from experiments.rl_calibration_20261026.environment import Panel
    from experiments.foundation_revision_20261024.contracts import observation
    from experiments.foundation_revision_20261024.accounting import action_to_holdings
    t=time.perf_counter();panel=Panel();probe=read(ROOT/'outputs/rl_calibration_20261026/diagnostics/TRAINING_PROBES.json')
    indices=probe['indices'][:8];holdings=probe['holdings'][:8];x=torch.tensor(np.stack([observation(panel.B[i],panel.X[i],panel.z[i],h,'B') for i,h in zip(indices,holdings)]))
    rows=[]
    for certificate in read(ROOT/'outputs/rl_calibration_20261026/TEACHER_REUSE_CERTIFICATE.json')['bridges']:
        file=ROOT/certificate['path'];assert sha(file)==certificate['sha256']
        state=torch.load(file,map_location='cpu',weights_only=False);state=state.get('actor',state)
        original=Actor(60,13);original.load_state_dict(state);constant=copy.deepcopy(original)
        with torch.no_grad():constant.log_std.weight.zero_();constant.log_std.bias.fill_(-1.5)
        assert torch.equal(original.distribution(x)[0],constant.distribution(x)[0])
        assert torch.equal(constant.distribution(x)[1],torch.full((len(x),13),-1.5))
        repeated=x.repeat_interleave(128,0);eps=torch.randn((len(repeated),13),generator=torch.Generator().manual_seed(818))
        for label,actor in [('saved',original),('constant_-1.5',constant)]:
            with torch.no_grad():
                action,_,lp=actor.from_shock(repeated,eps);det=actor.sample(x,None,True)[0]
            mc=np.stack([action_to_holdings(a) for a in action.numpy()]).reshape(len(x),128,14)
            deterministic=np.stack([action_to_holdings(a) for a in det.numpy()])
            rows.append(dict(seed=certificate['seed'],head=label,mean_entropy=float(-lp.mean()),
                deterministic_weights=deterministic,mean_stochastic_weights=mc.mean(1),mean_weight_sd=float(mc.std(1).mean()),
                mean_deterministic_stochastic_L1=float(abs(mc.mean(1)-deterministic).sum(1).mean())))
        work.wall()
    assert time.perf_counter()-t<300
    save(OUT/'TEACHER_CONSTANT_HEAD.json',dict(rows=rows,seconds=time.perf_counter()-t,new_teacher_fit=False,
        gradient_evidence_reused='outputs/rl_calibration_20261026/diagnostics/POLICY_PROBES.json; per-job TRAINING_GRADIENT_ACTION_DIAGNOSTICS_000000.json',
        interpretation='fixed training probe only; dispersion change is not a trained rescue or resolution of mean/entropy tension'))
    return dict(passed=True,seconds=time.perf_counter()-t)

def closure(work):
    import signal
    from . import runner,common
    from .reporting import select_candidate
    from .campaign import registry,scaled_schedule
    from .evaluation import evaluate
    from .resources import Resources
    panel=SyntheticPanel();c=engineering_config(max_cycles=4,warmup=2,capacity=16)
    base=OUT/'preflight/dispatcher_fixture';base.mkdir(exist_ok=True)
    job=dict(job_id='fixture',seed=47,arm='BXz');rng=global_rng()
    runner.run_job(panel,job,c,base/'uninterrupted',work)
    restore_global(rng);common.install_handler();original=runner.train_operation
    def intercepted(a,e,o,l,w):
        result=original(a,e,o,l,w)
        if l['transitions']==3:signal.raise_signal(signal.SIGINT)
        return result
    runner.train_operation=intercepted
    try:
        try:runner.run_job(panel,job,c,base/'interrupted',work)
        except Interrupted:pass
        assert read(base/'interrupted/JOB_STATUS.json')['status']=='INTERRUPTED'
    finally:runner.train_operation=original;common.install_handler()
    runner.run_job(panel,job,c,base/'interrupted',work,resume=True)
    def state(d):return torch.load(d/read(d/'LATEST.json')['path'],map_location='cpu',weights_only=False)
    equal(state(base/'uninterrupted'),state(base/'interrupted'))
    # Repeat from the same seed/global state, without migrating a checkpoint.
    restore_global(rng);runner.run_job(panel,job,c,base/'repeat',work);equal(state(base/'uninterrupted'),state(base/'repeat'))
    assert len(registry())==100 and sum(j['algorithm']=='SAC' for j in registry())==60
    assert len(development_jobs())==40
    assert scaled_schedule('SAC',[25000],494,807)['points']==[41000]
    assert scaled_schedule('SAC',[20000,25000,30000],494,807)['points']==[33000,41000,50000]
    tied=[dict(complete=True,score=.5,recipe='R0_L2_GPU',points=[10000],lr=.0003),dict(complete=True,score=.5-5e-7,recipe='R0_GPU',points=[25000],lr=.0003)]
    assert select_candidate(tied)['recipe']=='R0_GPU'
    # CPU/GPU critic/target/loss/gradient qualification with identical batches.
    cpu=Learner(47,engineering_config(device='cpu'));gpu=Learner(47,engineering_config())
    x=torch.tensor(np.random.default_rng(71).normal(size=(16,60)),dtype=torch.float32);eps=torch.tensor(np.random.default_rng(72).normal(size=(16,13)),dtype=torch.float32)
    losses=[];grad=[]
    for learner in (cpu,gpu):
        o=x.to(learner.device);shock=eps.to(learner.device);a,z,lp=learner.actor.from_shock(o,shock)
        with torch.no_grad():target=.01+.99*(torch.minimum(learner.t1(o,a),learner.t2(o,a))-.001*lp)
        loss=(learner.q1(o,a.detach())-target).square().mean()+(learner.q2(o,a.detach())-target).square().mean()
        loss.backward();losses.append(float(loss.detach()));grad.append([p.grad.detach().cpu() for p in learner.q1.parameters()])
    np.testing.assert_allclose(losses[0],losses[1],rtol=2e-5,atol=2e-6)
    for a,b in zip(*grad):np.testing.assert_allclose(a,b,rtol=2e-4,atol=3e-6)
    return dict(actual_SIGINT_dispatcher_exact=True,repeat_from_initial_exact=True,main_registry=100,development_registry=40,critic_loss_parity=losses,scaling_and_selection=True)

def final_qualification(work):
    from .evaluation import evaluate
    from .calendar_metrics import sessions,weekly
    from .algorithms import finite
    from .algorithms import ppo_terms
    from .prepare import effective_code
    from experiments.foundation_revision_20261024.accounting import daily_close
    results={}
    ratios=torch.tensor([[1.5],[.5]]);advantages=torch.tensor([[2.],[-2.]])
    policy,value_loss,_=ppo_terms(ratios.log(),torch.zeros_like(ratios),advantages,torch.tensor([[1.],[3.]]),torch.tensor([[2.],[1.]]))
    assert abs(float(policy)-(-.4))<1e-6 and float(value_loss)==2.5
    results['PPO_clipped_sign_cases_and_value_MSE']=True
    from .resources import Resources
    telemetry=Resources(OUT/'preflight');results['telemetry_before']=telemetry.sample()
    for device in ('cpu','cuda:0'):
        results[device]=smoke(work,'SAC','BXz',device,True,40)
    # Changed guard aggregation has exactly the same acceptance predicate;
    # ordinary Adam's host step counters remain explicitly checked.
    try:finite([torch.ones(2,device='cuda:0'),torch.tensor(float('nan'))],'injected NaN')
    except FloatingPointError:results['nonfinite_mixed_device_guard']=True
    else:raise AssertionError('NaN guard accepted invalid value')
    c=engineering_config(recipe='R0_L2_GPU',warmup=2,capacity=16,max_cycles=8)
    p=SyntheticPanel();a=Learner(47,c);e=p.environment('BXz',47,c.chunk);o=e.reset();l=new_loop()
    for _ in range(5):o,_=train_operation(a,e,o,l,work)
    saved=cpu_tree(dict(learner=a.state(),env=e.state(),obs=o.copy(),loop=copy.deepcopy(l)))
    for _ in range(4):o,_=train_operation(a,e,o,l,work)
    expected=cpu_tree(dict(learner=a.state(),env=e.state(),obs=o,loop=l))
    a=Learner(47,c);e=p.environment('BXz',47,c.chunk);a.restore(saved['learner']);e.restore(saved['env']);o=saved['obs'];l=saved['loop']
    for _ in range(4):o,_=train_operation(a,e,o,l,work)
    equal(expected,cpu_tree(dict(learner=a.state(),env=e.state(),obs=o,loop=l)))
    results['L2_update_and_recovery_exact']=True
    # Representative evaluator timing on a full synthetic NYSE 2014–18 path.
    # Conservatively charge daily ledger steps as preflight transitions here.
    rng=np.random.default_rng(8008);valid_dates=sessions('2014-01-01','2018-12-31')
    train_dates=p.u.loc[:'2013-12-31'].index;ix=train_dates.append(valid_dates)
    p.u=pd.DataFrame(rng.normal(.0001,.002,(len(ix),13)),index=ix);p.f=pd.DataFrame({'risk_free_return':.0001},index=ix)
    iso=valid_dates.isocalendar();valid_signals=pd.DatetimeIndex(pd.Series(valid_dates,index=valid_dates).groupby([iso.year.to_numpy(),iso.week.to_numpy()]).last())
    p.dates=p.dates[p.train].append(valid_signals);p.train=np.asarray(p.dates<'2014-01-01');p.valid=~p.train
    p.B=rng.normal(size=(len(p.dates),17));p.X=rng.normal(size=(len(p.dates),17));p.z=np.sin(np.arange(len(p.dates)))
    work.before(transitions=len(valid_dates));t=time.perf_counter()
    m=evaluate(p,[cpu_tree(a.actor.state_dict())],'BXz',OUT/'preflight/full_synthetic_evaluation',{'fixture':'1258-day synthetic calendar'},engineering=True,work=work)
    assert m['complete_weeks']==260 and m['excluded_partial_weeks']==2
    results['opening_and_closing_partial_weeks_verified']=True
    from .calendar_metrics import metrics
    historical=ROOT/'outputs/rl_calibration_20261026/calibration/jobs/R0__seed11__B/validation/update_025000'
    old_daily=pd.read_parquet(historical/'daily_path.parquet');old_weekly=weekly(old_daily);old_m=metrics(old_daily,old_weekly)
    assert abs(old_m['weekly_excess_sharpe']-read(historical/'METRICS.json')['weekly_excess_Sharpe_sqrt52'])<1e-12
    results['saved_development_metric_readback_no_policy_execution']=True
    results['evaluation']=dict(seconds=time.perf_counter()-t,days=len(valid_dates),financial_outcomes='synthetic only')
    # Stop after a Friday decision so a real pending next-close order must
    # survive. Resume from the hash-verified evaluation generation.
    from . import evaluation as evaluation_module,common
    from .storage import load_progress
    import signal
    small=SyntheticPanel();base=OUT/'preflight/evaluation_resume';states=[cpu_tree(a.actor.state_dict())]
    work.before(transitions=44)
    baseline=evaluate(small,states,'BXz',base/'baseline',{'fixture':'baseline'},engineering=True,work=work)
    original=evaluation_module.daily_close;calls=[0];common.install_handler()
    def interrupted_close(*args,**kw):
        result=original(*args,**kw);calls[0]+=1
        if calls[0]==7:signal.raise_signal(signal.SIGINT)
        return result
    evaluation_module.daily_close=interrupted_close
    try:
        try:evaluate(small,states,'BXz',base/'resumed',{'fixture':'resumed'},engineering=True,work=work)
        except Interrupted:pass
        s=load_progress(base/'resumed',{'fixture':'resumed'});assert s['cursor']==7 and s['pending'] is not None
    finally:evaluation_module.daily_close=original;common.install_handler()
    resumed=evaluate(small,states,'BXz',base/'resumed',{'fixture':'resumed'},engineering=True,work=work)
    equal(baseline,resumed)
    pd.testing.assert_frame_equal(pd.read_parquet(base/'baseline/daily_path.parquet'),pd.read_parquet(base/'resumed/daily_path.parquet'))
    results['pending_order_evaluation_SIGINT_resume_exact']=True
    pause=Resources(OUT/'preflight/synthetic_resource_pause');pause.dest.mkdir(exist_ok=True);sample_count=[0];commits=[0]
    def fake_sample():
        sample_count[0]+=1;pause.last=time.perf_counter()-11 if sample_count[0]==1 else time.perf_counter()
        return dict(synthetic_fixture=True,telemetry='AVAILABLE',temperature=83 if sample_count[0]==1 else 72,gpu_free=4*1024**3,
                    gpu_allocated=1000000,host_available=4*1024**3,disk_free=20*1024**3)
    pause.sample=fake_sample;pause.tick(lambda:commits.__setitem__(0,commits[0]+1));assert commits[0]==1 and sample_count[0]==2
    results['resource_pause_checkpoint_and_resume_at72']=True
    from .conventional import run_path
    small.p_high=np.full(len(small.dates),.5)
    prepared=dict(rolling={d:np.eye(13)*.002 for d in small.dates[small.valid]},means=np.zeros((2,13)),
                  covs=np.array([np.eye(13)*.001,np.eye(13)*.004]),pbar=.5,target=.008)
    work.before(transitions=66);benchmark=OUT/'preflight/synthetic_conventional'
    c1=run_path(small,prepared,'C1',benchmark/'C1',start='2014-01-01',end='2018-12-31',work=work)
    cm=run_path(small,prepared,'Cmean',benchmark/'Cmean',start='2014-01-01',end='2018-12-31',work=work)
    zero=run_path(small,prepared,'C1',benchmark/'zero_fee',fee=0.,start='2014-01-01',end='2018-12-31',work=work)
    equal(c1,cm);assert c1['fee_dollars']>0 and zero['fee_dollars']==0
    results['conventional_live_constant_and_own_cost_paths']=True
    t=time.perf_counter();file=OUT/'preflight/IO_ARRAY_FIXTURE.pt';atomic_torch(file,{'synthetic_array_not_experience':np.zeros((55000,137),np.float32)})
    results['checkpoint_IO']=dict(seconds=time.perf_counter()-t,bytes=file.stat().st_size,sha256=sha(file),fixture_only=True)
    ev1=torch.cuda.Event(enable_timing=True);ev2=torch.cuda.Event(enable_timing=True);ev1.record();a.update(work);ev2.record();torch.cuda.synchronize()
    assert ev1.elapsed_time(ev2)>0
    results['CUDA_optimizer_event_milliseconds']=ev1.elapsed_time(ev2);results['telemetry_after']=telemetry.sample()
    td=Learner(47,engineering_config('TD3',capacity=16));td.replay.restore(a.replay.state())
    targets_before=cpu_tree(td.t1.state_dict());td.update(work)
    equal(targets_before,cpu_tree(td.t1.state_dict()));assert td.actor_steps==0 and td.last['target_smoothing_abs_max']<=.5
    td.update(work);assert td.actor_steps==1
    assert any(not torch.equal(v,td.t1.state_dict()[k].cpu()) for k,v in targets_before.items())
    results['TD3_new_guard_delay_target_noise_and_target_update']=True
    po=Learner(47,engineering_config('PPO'));buffer={k:[] for k in empty_buffer()}
    initial=small.environment('BXz',47,5).reset()
    for _ in range(16):
        act,latent,lp,val=po.act(initial,rollout=True)
        for key,value in zip(buffer,(initial.copy(),latent,lp,val,.001,val,False,False)):buffer[key].append(value)
    po.ppo_minibatch(buffer,work);assert po.optimizer_steps==1
    results['PPO_new_guard_real_CUDA_minibatch']=True
    # Explicit boundary ledgers: order is decided after the signal return;
    # the next session's old units earn their return before close execution.
    records=[]
    for label,dates in [('opening',sessions('2020-01-02','2020-01-08')),('closing',sessions('2026-06-25','2026-06-30'))]:
        h=np.r_[np.zeros(13),1.] if label=='opening' else np.r_[.5,np.zeros(12),.5]
        wealth=1.;pending=None
        for date in dates:
            before=h.copy();h,wealth,row=daily_close(h,wealth,np.r_[.01,np.zeros(12)],.0001,target=pending)
            records.append(dict(boundary=label,date=str(date.date()),old_holdings=before.tolist(),order_executed=pending is not None,wealth=wealth,**row))
            pending=np.r_[.8,np.zeros(12),.2] if date in (pd.Timestamp('2020-01-03'),pd.Timestamp('2026-06-26')) else None
    save(OUT/'BOUNDARY_SYNTHETIC_LEDGERS.json',records);results['boundary_ledgers']=True
    results['qualified_code_hashes']=effective_code();results['physical_counts_this_attempt']=dict(transitions=work.t,optimizer_steps=work.o)
    return results
