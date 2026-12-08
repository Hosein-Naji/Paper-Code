import copy
import dataclasses
import random
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import torch
import numpy as np
import pandas as pd
from .common import *
from .data import MaskedPanel,check_schema
from .training import Work
from experiments.final_study_20261028.algorithms import Learner,Actor
from experiments.final_study_20261028.runner import train_operation,new_loop
from experiments.final_study_20261028.storage import commit,restore
from experiments.rl_calibration_20261026.environment import SignalEnvironment
from experiments.diagnostic_rescue_20261029.qualification import equal

QUAL=OUT/'qualification'
if os.environ.get('WO012_QUALIFICATION_ATTEMPT'):
    QUAL=QUAL/'attempts'/os.environ['WO012_QUALIFICATION_ATTEMPT']

def args(*a):return [sys.executable,'-B','-m','experiments.targeted_bx_retrain_20261030',*a]

class Meter:
    def __init__(self):self.t=self.o=0
    def before(self,transitions=0,optimizers=0):self.t+=transitions;self.o+=optimizers
    def wall(self):pass

def synthetic(seed=882,arm='BXz',mask=True):
    rng=np.random.default_rng(seed);dates=pd.bdate_range('2004-01-02',periods=3000);sig=dates[4::5]
    x=rng.normal(size=(len(sig),17));b=rng.normal(size=x.shape);z=rng.normal(size=len(sig))
    if mask:x[:,MASK]=0.
    return SignalEnvironment(dates,rng.normal(0,.004,(len(dates),13)),np.full(len(dates),.0001),sig,b,x,z,
                             cutoff=str(dates[-1].date()),arm=arm,seed=11,training=True,chunk=52)

def fixture(kind,device):
    random.seed(812);np.random.seed(813);torch.manual_seed(814)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(815)
    c=Config(device=device);l=Learner(11,c);e=synthetic();o=e.reset();loop=new_loop();meter=Meter()
    dest=QUAL/device.replace(':','_');dest.mkdir(parents=True,exist_ok=True)
    ident=dict(config=c.dictionary(),synthetic=True,fixture='full-production-shapes/warmup/batch/50k-ceiling')
    if kind=='suffix':o,loop=restore(dest/'prefix',ident,l,e)
    endpoint=5007 if kind=='prefix' else 5016
    while loop['transitions']<endpoint:
        o,_=train_operation(l,e,o,loop,meter)
        assert np.all(o[np.array(MASK)+17]==0)
    commit(dest/kind,ident,l,e,o,loop)
    save(dest/(kind+'_work.json'),dict(synthetic=True,transitions=meter.t,optimizer_steps=meter.o,cycles=l.cycles,
                                    capacity=c.capacity,batch=c.batch_size,warmup=c.warmup,max_cycles=c.max_cycles))

def bench_child(label,device):
    c=Config(device=device);l=Learner(11,c);rng=np.random.default_rng(12030)
    n=35000;o=rng.normal(size=(n,60)).astype(np.float32);o[:,np.array(MASK)+17]=0.;o[:,34:45]=0.;o[:,46:]=rng.dirichlet(np.ones(14),n)
    action=np.tile(np.r_[np.full(13,1/13),.5],(n,1)).astype(np.float32)
    for i in range(n):l.replay.add(o[i],action[i],float(rng.normal(0,.001)),o[(i+1)%n],False,False,True)
    e=synthetic();obs=e.reset();loop=new_loop();loop['transitions']=5000;m=Meter();start=time.perf_counter()
    while time.perf_counter()-start<20:
        if (QUAL/'benchmark/STOP.json').exists():break
        obs,_=train_operation(l,e,obs,loop,m)
    if device.startswith('cuda'):torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    save(QUAL/'benchmark'/(label+'.json'),dict(synthetic=True,device=device,seconds=elapsed,cycles=l.cycles,
        cycles_per_second=l.cycles/elapsed if elapsed>0 else 0.,transitions=m.t,optimizer_steps=m.o,replay_rows=n,capacity=c.capacity,batch=c.batch_size,
        stopped_by_resource_guard=(QUAL/'benchmark/STOP.json').exists()))

def benchmark():
    from .resources import Resources,pressure
    root=QUAL/'benchmark';root.mkdir(exist_ok=True);children=[];logs=[];samples=[];start=time.time();safe=True
    try:
        for i,device in enumerate(('cuda:0','cpu','cpu')):
            f=(root/f'worker{i}.log').open('w',encoding='utf8');logs.append(f)
            children.append(subprocess.Popen(args('bench-child','--label',f'worker{i}','--device',device),stdout=f,stderr=subprocess.STDOUT,creationflags=0x08000000))
        res=Resources(root/'telemetry.jsonl')
        while any(p.poll() is None for p in children):
            r=res.sample(force=True);samples.append(r)
            if pressure(r):safe=False;save(root/'STOP.json',dict(utc=utc(),reading=r))
            if time.time()-start>90:raise RuntimeError('90second synthetic capacity qualification timeout')
            time.sleep(1)
        if any(p.returncode for p in children):raise RuntimeError('Capacity qualification child failed; logs retained')
    finally:
        for p in children:
            if p.poll() is None:p.terminate();p.wait(timeout=10)
        for f in logs:f.close()
    workers=[read(root/f'worker{i}.json') for i in range(3)]
    result=dict(passed=safe,workers=workers,aggregate_cycles_per_second=sum(r['cycles_per_second'] for r in workers),
                peak_RAM_percent=max(r['memory_percent'] for r in samples),min_available_bytes=min(r['host_available'] for r in samples),
                peak_GPU_temperature=max(r.get('gpu_temperature') or 100 for r in samples),seconds=time.time()-start,
                forecast_caveat='Synthetic short simultaneous fixture; whole-run overhead and steady-state rate are uncertain')
    save(root/'RESULT.json',result);return result

def qualify():
    global QUAL
    attempt=__import__('uuid').uuid4().hex
    os.environ['WO012_QUALIFICATION_ATTEMPT']=attempt
    QUAL=OUT/'qualification/attempts'/attempt
    QUAL.mkdir(parents=True,exist_ok=True);start=time.time();checks=[]
    try:
        check_schema();base=Config();original=OriginalConfig()
        difference={k for k in base.dictionary() if base.dictionary()[k]!=original.dictionary()[k]}
        assert difference=={'phase','checkpoint_counts'} and not base.engineering and base.weight_decay==0
        checks.append('Original R0 numerical config unchanged; only separate phase identity/archive points; engineeringFalse')
        from experiments.final_study_20261028.final_data import FinalPanel
        p=FinalPanel();m=MaskedPanel();keep=[i for i in range(17) if i not in MASK]
        np.testing.assert_array_equal(p.B,m.B);np.testing.assert_array_equal(p.z,m.z)
        np.testing.assert_array_equal(p.X[:,keep],m.X[:,keep]);assert np.all(m.X[:,MASK]==0)
        assert m.u.index.max()<=pd.Timestamp('2019-12-31') and len(m.dates)==808
        eb=m.environment('BX_M',11);ez=m.environment('BXz_M',11)
        for i in (0,1,52,400):
            ob=eb.reset(start=i);oz=ez.reset(start=i)
            np.testing.assert_array_equal(ob[:45],oz[:45]);np.testing.assert_array_equal(ob[46:],oz[46:])
            assert ob[45]==0 and oz[45]==np.float32(p.z[i])
            assert np.all(oz[np.array(MASK)+17]==0) and np.all(oz[34:45]==0)
        deploy=MaskedPanel(deploy=True);baseline=FinalPanel(deploy=True)
        np.testing.assert_array_equal(deploy.B,baseline.B);np.testing.assert_array_equal(deploy.z,baseline.z)
        np.testing.assert_array_equal(deploy.X[:,keep],baseline.X[:,keep]);assert np.all(deploy.X[:,MASK]==0)
        checks.append('Real fitting/deployment arrays: exact four standardized zeros; original B,other13X,frozen z unchanged; pair differs only coordinate45')
        del p,m,deploy,baseline,eb,ez
        # Full production capacity,batch,warmup; only the synthetic trajectory
        # stops early. No financial transition or final-performance selection.
        for device in ('cpu','cuda:0'):
            for kind in ('full','prefix','suffix'):
                r=subprocess.run(args('fixture','--kind',kind,'--device',device),capture_output=True,text=True,timeout=150,creationflags=0x08000000)
                atomic_bytes(QUAL/f'{device.replace(":","_")}_{kind}.log',(r.stdout+r.stderr).encode('utf8'))
                if r.returncode:raise RuntimeError('Exact resume fixture failed: '+device+' '+kind+' '+r.stderr)
            d=QUAL/device.replace(':','_');c=Config(device=device)
            ident=dict(config=c.dictionary(),synthetic=True,fixture='full-production-shapes/warmup/batch/50k-ceiling')
            def load(which):
                ptr=read(d/which/'LATEST.json');assert sha(d/which/ptr['path'])==ptr['sha256']
                return torch.load(d/which/ptr['path'],map_location='cpu',weights_only=False)
            full=load('full');split=load('suffix')
            # Timing is observational; it never feeds the learning update.
            full['loop'].pop('timing');split['loop'].pop('timing');equal(full,split)
            replay=full['learner']['replay']
            for k in ('obs','next_obs'):
                arr=replay['arrays'][k]
                assert np.all(arr[:,np.array(MASK)+17]==0.)
                assert np.all(arr[:,34:45]==0.)
            assert full['learner']['cycles']==16 and full['learner']['optimizer_steps']==48
            checks.append(f'Fresh-process bit-exact {device} resume: full learner/replay/optimizers/alpha/global+named RNG/env/holdings;5k warmup+16cycles')
        # Explicit original-R0 same-backend initial and one-update calculation.
        c=Config(device='cpu');a=Learner(23,c);b=Learner(23,OriginalConfig(device='cuda:0'))
        for name in a.network_names:
            equal({k:v.detach().cpu() for k,v in getattr(a,name).state_dict().items()},
                  {k:v.detach().cpu() for k,v in getattr(b,name).state_dict().items()})
        del a,b
        checks.append('Fresh masked CPU/qualified-originalCUDA initial network tensors agree; cross-device learning trajectories are not required identical')
        # Same CUDA device, original Config versus new Config: the numerical
        # update must match exactly, including reward/Bellman/temperature.
        aa=Learner(47,Config());bb=Learner(47,OriginalConfig())
        env=synthetic();obs=env.reset();rng_update=np.random.default_rng(12012)
        for _ in range(300):
            action=aa.act(obs);nxt,reward,term,trunc,info=env.step(action)
            expected=sum(np.log1p(row['net_return'])-2.5*row['net_return']**2 for row in info['daily'])
            np.testing.assert_allclose(reward,expected,rtol=0,atol=1e-15)
            for ll in (aa,bb):ll.replay.add(obs,action,reward,nxt,term,trunc,info['bootstrap_valid'])
            obs=env.reset() if trunc else nxt
        # Replay and exploration streams match before identical sampled updates.
        bb.exploration.set_state(aa.exploration.get_state())
        aa.update(Meter());bb.update(Meter())
        sa,sb=aa.state(),bb.state()
        for st in (sa,sb):st.pop('config');st.pop('global_rng')
        equal(sa,sb);del aa,bb
        checks.append('Exact originalConfig versus revisedConfig CUDA update: identical actor/critics/targets/Adam/alpha/replay,named RNG; original net-return reward reproduced')
        from .evaluation import evaluate,target_from_actions
        rng=np.random.default_rng(882);dates=pd.bdate_range('2020-01-02',periods=20);signals=dates[1::5]
        x=rng.normal(size=(len(signals),17));x[:,MASK]=0
        panel=SimpleNamespace(u=pd.DataFrame(rng.normal(0,.003,(20,13)),index=dates),
            f=pd.DataFrame(dict(risk_free_return=np.full(20,.0001)),index=dates),dates=signals,
            B=rng.normal(size=(len(signals),17)),X=x,z=rng.normal(size=len(signals)),synthetic=True)
        states=[]
        for seed in (11,23,47):
            torch.manual_seed(seed);states.append(copy.deepcopy(Actor(60,13,(128,128)).state_dict()))
        ident=dict(synthetic=True,contract='WO012 original effective-target own account')
        evaluate(panel,states,'BXz',QUAL/'eval_full',ident,engineering=True)
        try:evaluate(panel,states,'BXz',QUAL/'eval_split',ident,engineering=True,fault_cursor=2)
        except Stop:pass
        else:raise AssertionError('Pending-order stop was not exercised')
        evaluate(panel,states,'BXz',QUAL/'eval_split',ident,engineering=True)
        from experiments.final_study_20261028.evaluation import evaluate as old_evaluate
        old_evaluate(panel,states,'BXz',QUAL/'eval_reference',ident,start='2020-01-01',end='2026-06-30',engineering=True)
        for n in ('daily_path.parquet','decisions.parquet'):
            expected=pd.read_parquet(QUAL/'eval_full'/n)
            for suffix in ('eval_split','eval_reference'):pd.testing.assert_frame_equal(expected,pd.read_parquet(QUAL/suffix/n),check_exact=True)
        for r in pd.read_parquet(QUAL/'eval_full/decisions.parquet').itertuples():
            np.testing.assert_allclose(target_from_actions(r.member_actions),r.proposed_effective_target,atol=0,rtol=0)
        checks.append('Three-member own-feedback evaluator equals original evaluator exactly; pending next-close order resumes exactly; effective targets averaged')
        from .campaign import stage_b_allowed
        for vals in ((True,False,40,40),(True,True,39,40),(True,True,40,39),(False,True,40,40)):
            try:stage_b_allowed(*vals)
            except RuntimeError:pass
            else:raise AssertionError('Appendix barrier bypassed')
        stage_b_allowed(True,True,40,40)
        budget_path=QUAL/'synthetic_budget.json'
        if budget_path.exists():budget_path.unlink()
        one=stage_budget(budget_path,37.,1000);two=stage_budget(budget_path,0.,100000)
        assert one==two and one['deadline_epoch']==11763 and one['training_deadline_epoch']==10563
        checks.append('Incomplete or unpublished appendix blocks StageB; one3h budget charges preparation,reserves20min,includes downtime,never resets')
        from .resources import Resources,pressure
        bad=dict(host_available=1_700_000_000,gpu_temperature=50,gpu_free_MiB=5000,disk_free=20*1024**3)
        with patch('experiments.targeted_bx_retrain_20261030.resources.resource_sample',return_value=bad),patch('psutil.virtual_memory',return_value=SimpleNamespace(percent=87.)):
            res=Resources(QUAL/'cached_resource.jsonl');r=res.sample();assert res.sample() is r and pressure(r)
        checks.append('Unsafe resource sample remains authoritative between polls; original WO01188%/1.8GB/80C safeguards retained')
        from .inference import bootstrap
        from experiments.final_study_20261028.inference import bootstrap_mode
        rr={k:rng.normal(.001,.01,(5,40)) for k in ('B','Bz','BX','BXz')};rf=np.full(40,.0001)
        for mode in ('time_only','joint','seed_only'):
            actual=bootstrap(rr,rf,mode,reps=200);wanted=bootstrap_mode(rr,rf,mode=mode,reps=200)
            equal(actual['point'],wanted['point']);equal(actual['intervals'],wanted['intervals'])
        checks.append('New responsive inference exactly matches original reference for all4contrasts/three modes at identical200 synthetic draws')
        result=benchmark();checks.append('Representative concurrent originalR0/masked replay fixture; device map chosen from capacity only')
        # Keep production fresh: fixtures are in qualification/, never jobs/.
        assert not list((OUT/'jobs').glob('*/LATEST.json'))
        work=[]
        for p in QUAL.glob('*/*_work.json'):work.append(read(p))
        result=dict(passed=True,checks=checks,seconds=time.time()-start,
            actual_fixture_transitions=sum(r['transitions'] for r in work),actual_fixture_optimizer_steps=sum(r['optimizer_steps'] for r in work),
            benchmark=result,real_training_updates=0,real_actor_financial_rollouts=0,attempt=attempt,
            source_code={p.name:sha(p) for p in CODE.glob('*.py') if p.name!='prepare.py'},utc=utc())
        save(QUAL/'RESULT.json',result)
        save(OUT/'qualification/RESULT.json',result)
        print(__import__('json').dumps(read(QUAL/'RESULT.json'),indent=2))
    except BaseException as ex:
        import traceback
        append(OUT/'preparation_failures.jsonl',dict(utc=utc(),error=repr(ex),traceback=traceback.format_exc()))
        raise
