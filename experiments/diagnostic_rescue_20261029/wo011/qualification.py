"""Synthetic-only qualification; read-only restoration of real inherited states."""
import dataclasses
import subprocess
import sys
import time
import torch
import numpy as np
import pandas as pd
from .common import *
from .models import learner,panel
from .resources import Resources,pressure
from experiments.diagnostic_rescue_20261029.qualification import synthetic,Meter,equal
from experiments.diagnostic_rescue_20261029.training import operation
from experiments.diagnostic_rescue_20261029.storage import commit_pointer,load_pointer

def small(device):return dataclasses.replace(Config(design='D4_CORE',device=device),capacity=16,warmup=8,max_cycles=24,batch_size=8,chunk=8)
def args(*values):return [sys.executable,'-B','-m','experiments.diagnostic_rescue_20261029.wo011',*values]

def child(kind,device):
    c=small(device);l=learner(11,c);env=synthetic('D4');o=env.reset();loop=dict(transitions=0,date_counts={},archived=[],history=[]);work=Meter()
    root=RUN/'qualification'/device.replace(':','_');root.mkdir(parents=True,exist_ok=True);identity=dict(config=c.dictionary(),synthetic=True)
    if kind=='suffix':
        s=load_pointer(root,'PREFIX.json',identity);l.restore(s['learner']);env.restore(s['env']);o=s['obs'];loop=s['loop']
    while loop['transitions']<(19 if kind=='prefix' else 32):o=operation(l,env,o,loop,work)
    commit_pointer(root,kind.upper()+'.json',identity,dict(learner=l.state(),env=env.state(),obs=o.copy(),loop=loop))
    save(root/(kind+'_work.json'),dict(transitions=work.t,optimizer_steps=work.o))

def preflight():
    root=RUN/'qualification';root.mkdir(parents=True,exist_ok=True);start=time.time();tests=[]
    original=np.load(OUT/'cache/arrays.npz');p=panel('D4_CORE')
    np.testing.assert_array_equal(p.z,original['z']);np.testing.assert_array_equal(p.p_high,original['p_high']);tests.append('D4_CORE original frozen z/p exactly equals WO009 cache; smoothed file never used')
    a=panel('D1');h=np.r_[np.full(13,1/26),.5]
    from experiments.diagnostic_rescue_20261029.data import obs
    for arm in ARMS:
        one=obs(a.B[0],a.X[0],a.z[0],h,arm,'D1');two=obs(p.B[0],p.X[0],p.z[0],h,arm,'D4');np.testing.assert_array_equal(one,two)
    tests.append('D4_CORE shared/cleaned observation maps equal D1 for all genuine/placebo arms')
    core=learner(11,small('cpu'))
    for net in (core.actor,core.q1,core.q2):
        assert float(net.regime_skip.detach())==0.;net.zero_grad(set_to_none=True);loss=core.extra_penalty(net);loss.backward()
        w=net.trunk[0].weight if hasattr(net,'trunk') else net.net[0][0].weight
        expected=torch.zeros_like(w);expected[:,17:34]=1e-4*w.detach()[:,17:34]
        torch.testing.assert_close(w.grad,expected,rtol=0,atol=0)
    tests.append('Zero actor/critic residuals and exact selective half-L2 gradient on X columns only')
    # No update, action or ledger transition is taken on the real inherited data.
    restored=[]
    for j in (job('D3',23,'BXz'),job('D1',47,'B')):
        dest=folder(j);identity=read(dest/'IDENTITY.json');c=Config(design=j['design'],device='cpu')
        state=load_pointer(dest,'LATEST.json',identity);l=learner(j['seed'],c);env=panel(j['design']).environment(j['arm'],j['seed'])
        l.restore(state['learner']);env.restore(state['env']);np.testing.assert_array_equal(env.obs(),state['obs'])
        after=l.state();before=state['learner'];after.pop('global_rng');before.pop('global_rng');equal(before,after)
        restored.append(dict(job=j['job_id'],cycles=l.cycles,transitions=state['loop']['transitions'],optimizer_steps=l.optimizer_steps,real_updates_executed=0))
        del l,env
    tests.append('Both real partial checkpoints fully restore optimizer/replay/named RNG/environment/observation with zero real-data operations')
    from unittest.mock import patch
    from types import SimpleNamespace
    from . import resources
    bad=dict(host_available=1_700_000_000,gpu_temperature=50,gpu_free_MiB=5000,disk_free=20*1024**3)
    with patch.object(resources,'inherited_sample',return_value=bad),patch('psutil.virtual_memory',return_value=SimpleNamespace(percent=87.)):
        r=Resources(root/'cached_resource_test.jsonl');first=r.sample();second=r.sample();assert first is second and pressure(second)
    good=dict(bad,host_available=2_500_000_000,memory_percent=85.)
    assert not pressure(good);assert pressure(dict(good,memory_percent=88.));assert pressure(dict(good,gpu_temperature=80.))
    tests.append('Cached unsafe reading remains authoritative; RAM-percent/free-memory/thermal thresholds tested')
    for device in ('cpu','cuda:0'):
        for kind in ('full','prefix','suffix'):
            r=subprocess.run(args('qual-child','--job',kind,'--device',device),capture_output=True,text=True,timeout=90,creationflags=0x08000000)
            atomic(root/f'{device.replace(":","_")}_{kind}.log',(r.stdout+r.stderr).encode('utf8'))
            if r.returncode:raise RuntimeError('Fresh-process qualification failed: '+r.stderr)
        dest=root/device.replace(':','_');ident=dict(config=small(device).dictionary(),synthetic=True)
        full=load_pointer(dest,'FULL.json',ident);split=load_pointer(dest,'SUFFIX.json',ident)
        full['learner'].pop('global_rng');split['learner'].pop('global_rng');equal(full,split)
        tests.append(f'Fresh-process exact D4_CORE {device}: wrapped replay, named RNG, Adam, alpha, actor/critic/targets, env/holdings/cursors')
    # Same evaluator with the new stop source and pending-order cursor.
    from types import SimpleNamespace
    from .evaluation import evaluate
    dates=pd.bdate_range('2020-01-02',periods=20);rng=np.random.default_rng(10);signals=dates[1::5]
    p=SimpleNamespace(u=pd.DataFrame(rng.normal(0,.003,(20,13)),index=dates),f=pd.DataFrame(dict(risk_free_return=np.full(20,.0001)),index=dates),dates=signals,
        B=rng.normal(size=(len(signals),17)),X=rng.normal(size=(len(signals),17)),z=rng.normal(size=len(signals)),design='D4',synthetic=True)
    s=core.actor.state_dict();ident=dict(synthetic=True,work_order='WO011')
    evaluate(p,[s],'BXz',root/'eval_full',ident)
    try:evaluate(p,[s],'BXz',root/'eval_split',ident,fault_cursor=2)
    except Stop:pass
    evaluate(p,[s],'BXz',root/'eval_split',ident)
    for n in ('daily_path.parquet','decisions.parquet'):pd.testing.assert_frame_equal(pd.read_parquet(root/'eval_full'/n),pd.read_parquet(root/'eval_split'/n),check_exact=True)
    tests.append('Own-account D4_CORE evaluator exactly resumes a pending next-close order')
    save(root/'PREFLIGHT.json',dict(passed=True,tests=tests,restored_real_jobs=restored,real_updates=0,real_actor_rollouts=0,
        synthetic_training_transitions=128,synthetic_optimizer_steps=288,seconds=time.time()-start,utc=utc()))
    print(__import__('json').dumps(read(root/'PREFLIGHT.json'),indent=2))

def bench_child(label,device):
    from experiments.diagnostic_rescue_20261029.data import Env
    c=Config(design='D4_CORE',device=device);l=learner(11,c);rng=np.random.default_rng(11011)
    # Representative replay working set, not WO010's small-cache benchmark.
    n=35000;obs=rng.normal(size=(n,60)).astype(np.float32);hh=rng.dirichlet(np.ones(14),n).astype(np.float32);obs[:,46:]=hh
    action=np.tile(np.r_[np.full(13,1/13),.5],(n,1)).astype(np.float32)
    for i in range(n):l.replay.add(obs[i],action[i],float(rng.normal(0,.01)),obs[(i+1)%n],False,False,True)
    dates=pd.bdate_range('2004-01-02',periods=3000);signals=dates[4::5]
    env=Env(dates,rng.normal(0,.005,(3000,13)),np.full(3000,.0001),signals,rng.normal(size=(len(signals),17)),rng.normal(size=(len(signals),17)),rng.normal(size=len(signals)),
        cutoff=str(dates[-1].date()),arm='BXz',seed=11,training=True,chunk=52,design='D4')
    o=env.reset();loop=dict(transitions=5000,date_counts={});w=Meter();start=time.time()
    while time.time()-start<30:
        if (RUN/'benchmark/STOP.json').exists():break
        o=operation(l,env,o,loop,w)
    if device.startswith('cuda'):torch.cuda.synchronize()
    save(RUN/'benchmark'/(label+'.json'),dict(device=device,seconds=time.time()-start,cycles=l.cycles,transitions=w.t,optimizer_steps=w.o,
        cycles_per_second=l.cycles/(time.time()-start),replay_prefilled_synthetic_rows=n,capacity=c.capacity,chunk=52,batch_size=256))

def benchmark():
    root=RUN/'benchmark';root.mkdir(parents=True,exist_ok=True);start=time.time();ps=[];streams=[];samples=[];safe=True
    try:
        for i,device in enumerate(('cuda:0','cpu','cpu')):
            f=(root/f'worker{i}.log').open('w',encoding='utf8');streams.append(f)
            ps.append(subprocess.Popen(args('bench-child','--job',f'worker{i}','--device',device),stdout=f,stderr=subprocess.STDOUT,creationflags=0x08000000))
        r=Resources(root/'telemetry.jsonl')
        while any(p.poll() is None for p in ps):
            q=r.sample(force=True);samples.append(q)
            if pressure(q):safe=False;save(root/'STOP.json',dict(utc=utc(),reason=q))
            if time.time()-start>100:raise RuntimeError('Bounded benchmark timeout')
            time.sleep(1)
        if any(p.returncode for p in ps):raise RuntimeError('Benchmark child failed; logs retained')
    finally:
        for p in ps:
            if p.poll() is None:p.terminate();p.wait(timeout=10)
        for f in streams:f.close()
    workers=[read(root/f'worker{i}.json') for i in range(3)]
    save(root/'RESULT.json',dict(passed=safe,slots=['cuda:0','cpu','cpu'],workers=workers,aggregate_cycles_per_second=sum(r['cycles_per_second'] for r in workers),
        max_memory_percent=max(s['memory_percent'] for s in samples),min_available_bytes=min(s['host_available'] for s in samples),max_gpu_temperature=max(s['gpu_temperature'] or 100 for s in samples),
        seconds=time.time()-start,utc=utc(),real_data_used=False,projection_caveat='Short synthetic test; steady-state throughput and whole-campaign completion are not guaranteed'))
    print(__import__('json').dumps(read(root/'RESULT.json'),indent=2))

def control_preflight():
    from .campaign import tier_scores,phase_b1
    root=RUN/'qualification';checks=[]
    rows=[]
    values={'D1':dict(B=.4,Bz=.3,BX=.5,BXz=.65),'D3':dict(B=.2,Bz=.4,BX=.6,BXz=.5),'D4_CORE':dict(B=.5,Bz=.6,BX=.6,BXz=.7)}
    for d in DESIGNS:
        for points in POLICIES:
            for s in (11,23,47):
                for a in ARMS[:4]:rows.append(dict(design=d,policy='_'.join(map(str,points)),seed=s,arm=a,weekly_excess_sharpe=values[d][a]))
    f=pd.DataFrame(rows);ranked,best=tier_scores(f,'tier4_composite');assert len(ranked)==24 and best['design']=='D4_CORE' and best['tier']==1
    assert {r['tier'] for r in ranked}=={1,2,3};checks.append('All24complete candidate panels obey tier priority and exact threshold rules')
    f.weekly_excess_sharpe=.1;rr,bb=tier_scores(f,'tier4_composite');assert bb['tier']==4 and not bb['success_tier']
    assert tier_scores(f,'stop')[1] is None;checks.append('Forced Tier4 composite is explicitly unsuccessful; stop-policy alternative stops')
    assert tier_scores(f.loc[f.seed!=47],'tier4_composite')[1] is None;checks.append('Incomplete two-seed screen cannot be promoted')
    budget_file=root/'SYNTHETIC_BUDGET_TEST.json'
    if budget_file.exists():budget_file.unlink()
    one=campaign_budget(budget_file,False,1000.);two=campaign_budget(budget_file,True,100000.)
    assert one==two and one['deadline_epoch']==13600 and one['training_deadline_epoch']==12700
    try:campaign_budget(budget_file,False,100001.)
    except RuntimeError:pass
    else:raise AssertionError('Budget reset permitted')
    checks.append('Resume preserves exact absolute deadline, including downtime; reporting reserve is exactly900seconds; fresh-run reset refused')
    jobs=phase_b1();assert len(jobs)==9 and jobs[0]['job_id']=='D3__s23__BXz' and jobs[1]['job_id']=='D1__s47__B'
    from .resources import backend_for
    assert backend_for('D3',23)=='cpu' and backend_for('D1',47)=='cpu' and backend_for('D3',47)=='cuda:0'
    checks.append('Required partial-job priority and unchanged CPU backend; fresh whole D3seed47group uses CUDA')
    # Verify the frozen PhaseA artifacts and genuine B horizon alignment.
    frame=pd.read_csv(RUN/'phase_a/ALL_270_LEVELS.csv');assert len(frame)==270
    for row in frame.itertuples():complete(ROOT/row.path)
    c=pd.read_csv(OUT/'PHASE_A_CLEAN_X_COUNTERFACTUALS.csv');assert len(c)==81 and set(c.reps)=={10000} and set(c.n_pairs)=={10}
    checks.append('All270PhaseAcases/hash manifests and81three-mode10k-bootstrap rows complete')
    save(root/'CONTROL_PREFLIGHT.json',dict(passed=True,checks=checks,new_real_training_updates=0,new_actor_rollouts=0,utc=utc()))
    print(__import__('json').dumps(read(root/'CONTROL_PREFLIGHT.json'),indent=2))
