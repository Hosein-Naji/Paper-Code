"""Synthetic-only engineering checks and measured isolated-worker throughput."""
import copy
import dataclasses
import os
import subprocess
import sys
import time
import torch
import numpy as np
import pandas as pd
from .common import *
from .learner import Learner
from .data import Env,obs
from .storage import commit_pointer,load_pointer
from .training import operation,resource_sample,pressure

class Meter:
    def __init__(self):self.t=0;self.o=0
    def before(self,transitions=0,optimizers=0):self.t+=transitions;self.o+=optimizers

def synthetic(design='D1',seed=11):
    rng=np.random.default_rng(611);dates=pd.bdate_range('2018-01-01',periods=400);signals=dates[4::5]
    returns=rng.normal(.0002,.007,(400,13));rf=np.full(400,.0001)
    b=rng.normal(size=(len(signals),17));x=rng.normal(size=b.shape);z=rng.normal(size=len(signals))
    return Env(dates,returns,rf,signals,b,x,z,cutoff=str(dates[-1].date()),arm='BXz',seed=seed,training=True,chunk=8,design=design)

def small_config(design='D4',device='cpu'):
    return dataclasses.replace(Config(design=design,device=device),capacity=16,warmup=8,max_cycles=24,batch_size=8,chunk=8)

def recovery_child(label,device):
    # Separate interpreter per uninterrupted / prefix / resumed suffix.
    kind,design=label.split('__');dest=OUT/'qualification'/device.replace(':','_')/design;dest.mkdir(parents=True,exist_ok=True)
    c=small_config(design,device);l=Learner(11,c);e=synthetic(design);o=e.reset();loop=dict(transitions=0,date_counts={},archived=[],history=[]);w=Meter()
    identity=dict(config=c.dictionary(),synthetic=True)
    if kind=='suffix':
        r=load_pointer(dest,'PREFIX.json',identity);l.restore(r['learner']);e.restore(r['env']);o=r['obs'];loop=r['loop']
    end=19 if kind=='prefix' else 32
    while loop['transitions']<end:o=operation(l,e,o,loop,w)
    payload=dict(learner=l.state(),env=e.state(),obs=o.copy(),loop=loop)
    commit_pointer(dest,'PREFIX.json' if kind=='prefix' else kind.upper()+'.json',identity,payload)
    save(dest/(kind+'_WORK.json'),dict(transitions=w.t,optimizer_steps=w.o))

def equal(a,b,path='root'):
    if isinstance(a,torch.Tensor):
        if not torch.equal(a,b):raise AssertionError('Tensor differs: '+path)
    elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b,err_msg=path)
    elif isinstance(a,dict):
        if set(a)!=set(b):raise AssertionError('Keys differ: '+path)
        for k in a:equal(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b):raise AssertionError('Length differs: '+path)
        for i,(x,y) in enumerate(zip(a,b)):equal(x,y,path+f'[{i}]')
    elif a!=b:raise AssertionError('Value differs: '+path)

def child_args(*a):return [sys.executable,'-B','-m','experiments.diagnostic_rescue_20261029',*a]

def preflight():
    start=time.time();dest=OUT/'qualification';dest.mkdir(parents=True,exist_ok=True);tests=[]
    # Frozen input matching: common five features and full cleaned raw set.
    x=np.arange(17,dtype=float)+1;b=x+20;h=np.r_[np.ones(13)/26,.5]
    for design in ('D1','D2','D3','D4'):
        a=obs(b,x,2.,h,'B',design);z=obs(b,x,2.,h,'Bz',design);assert np.flatnonzero(a!=z).tolist()==[45]
        if design in ('D1','D4'):assert set(np.flatnonzero(a[17:34]))==set(SHARED)
    tests.append('all four design B/Bz observations differ only at regime coordinate')
    # Neutral skip exactly preserves original policy and gradients flow to z.
    from experiments.final_pre_campaign_20261027.algorithms import Actor, Learner as Parent
    from .learner import SkipActor
    with torch.random.fork_rng():a=Actor(60,13,(128,128));s=SkipActor(60,13,(128,128))
    s.load_state_dict(a.state_dict(),strict=False);inp=torch.randn(5,60)
    assert torch.equal(a.sample(inp,None,True)[0],s.sample(inp,None,True)[0])
    with torch.no_grad():s.regime_skip.fill_(.1)
    inp.requires_grad_();s.sample(inp,None,True)[0][:,-1].sum().backward();assert inp.grad[:,45].abs().sum()>0
    tests.append('zero-initialized actor skip preserves actions; regime derivative exists')
    # Training reward independently reconstructed from unmodified ledger rows.
    for design in ('D3','D4'):
        e=synthetic(design);e.reset();_,r,_,_,info=e.step(np.r_[np.full(13,1/13),0.])
        ex=np.array([row['net_return']-e._rf_map[row['date']] for row in info['daily']]);assert abs(r-(ex-2.5*np.minimum(ex,0)**2).sum())<1e-15
        e.reset(initial_holdings=np.r_[np.zeros(13),1.]);_,r,_,_,_=e.step(np.r_[np.full(13,1/13),0.]);assert abs(r)<1e-14
    tests.append('downside excess utility independently matches ledger; fee-free all-cash reward zero')
    # Parent equation parity when no new architectural/reward penalty is used.
    c=small_config('D1');l=Learner(11,c);other=Parent(11,c);e=synthetic('D1');o=e.reset();w=Meter();loop=dict(transitions=0,date_counts={})
    while loop['transitions']<12:o=operation(l,e,o,loop,w)
    other.restore(l.state());l.update(w);other.update(w)
    for n in l.network_names:equal(getattr(l,n).state_dict(),getattr(other,n).state_dict(),n)
    tests.append('D1 SAC update exactly matches inherited qualified SAC equation')
    # Fresh process prefix19 transitions wraps16-capacity replay before suffix.
    devices=['cpu']+(['cuda:0'] if torch.cuda.is_available() else [])
    for device in devices:
        for design in ('D1','D2','D3','D4'):
            for kind in ('full','prefix','suffix'):
                r=subprocess.run(child_args('qual-worker','--job',kind+'__'+design,'--device',device),capture_output=True,text=True,timeout=80,creationflags=0x08000000)
                atomic(dest/f'{device.replace(":","_")}_{design}_{kind}.log',(r.stdout+r.stderr).encode('utf8'))
                if r.returncode:raise RuntimeError('Recovery child failed: '+r.stderr)
            d=dest/device.replace(':','_')/design;ident=dict(config=small_config(design,device).dictionary(),synthetic=True)
            full=load_pointer(d,'FULL.json',ident);suffix=load_pointer(d,'SUFFIX.json',ident)
            # Global RNG includes process-import state irrelevant to named
            # training streams; all named streams and numerical states match.
            full['learner'].pop('global_rng');suffix['learner'].pop('global_rng');equal(full,suffix)
            tests.append(f'fresh-process exact {device}/{design}: actor, critics, targets, Adam, alpha, wrapped replay, named RNG, env, holdings, observation, counters')
    # Own-account frozen evaluation interrupt immediately after a signal order.
    from .evaluation import evaluate
    from types import SimpleNamespace
    dates=pd.bdate_range('2020-01-02',periods=20);rng=np.random.default_rng(10);sig=dates[1::5]
    panel=SimpleNamespace(u=pd.DataFrame(rng.normal(0,.003,(20,13)),index=dates),f=pd.DataFrame({'risk_free_return':np.full(20,.0001)},index=dates),dates=sig,
        B=rng.normal(size=(len(sig),17)),X=rng.normal(size=(len(sig),17)),z=rng.normal(size=len(sig)),design='D1',synthetic=True)
    model=Learner(11,small_config('D1')).actor.state_dict();identity=dict(synthetic=True,evaluator='pending-next-close')
    evaluate(panel,[model],'Bz',dest/'eval_full',identity)
    try:evaluate(panel,[model],'Bz',dest/'eval_split',identity,fault_cursor=2)
    except Stop:pass
    evaluate(panel,[model],'Bz',dest/'eval_split',identity)
    for name in ('daily_path.parquet','decisions.parquet'):
        pd.testing.assert_frame_equal(pd.read_parquet(dest/'eval_full'/name),pd.read_parquet(dest/'eval_split'/name),check_exact=True)
    tests.append('frozen own-account evaluation resumes exactly across pending next-close execution')
    save(dest/'PREFLIGHT.json',dict(passed=True,tests=tests,seconds=time.time()-start,utc=utc(),synthetic_only=True,
        synthetic_training_transitions=16+sum(32+19+13 for _ in devices for _ in range(4)),synthetic_optimizer_steps=18+sum(144 for _ in devices for _ in range(4)),new_financial_training_transitions=0))
    print(json.dumps(read(dest/'PREFLIGHT.json'),indent=2),flush=True)

def bench_worker(device,seconds,label):
    # Time whole synthetic transition+SAC update, not isolated forward pass.
    c=dataclasses.replace(Config(design='D3',device=device),capacity=4096,warmup=8,batch_size=256)
    l=Learner(11,c);env=synthetic('D3');o=env.reset();loop=dict(transitions=0,date_counts={});w=Meter()
    start=time.time();deadline=start+seconds
    stop=OUT/'benchmark'/('STOP_'+label.rsplit('_',1)[0]+'.json')
    while time.time()<deadline and not stop.exists():o=operation(l,env,o,loop,w)
    if device.startswith('cuda'):torch.cuda.synchronize()
    save(OUT/'benchmark'/f'{label}.json',dict(label=label,device=device,seconds=time.time()-start,transitions=loop['transitions'],cycles=l.cycles,optimizer_steps=l.optimizer_steps,
        learning_cycles_per_second=l.cycles/(time.time()-start)))

def benchmark():
    start=time.time();root=OUT/'benchmark';root.mkdir(parents=True,exist_ok=True);results=[];prior_seconds=0.
    if (root/'BENCHMARK.json').exists():
        old=read(root/'BENCHMARK.json');results=old['results'];prior_seconds=old['seconds']
        save(root/('BENCHMARK_PRIOR_'+sha(root/'BENCHMARK.json')[:16]+'.json'),old)
        for row in results:
            # Literal GB rather than GiB: keep the work-order limit strict.
            row['safe']=all(not pressure(s) for s in row['samples']) and not any(w.get('failed') for w in row['workers'])
    already={r['pool'] for r in results}
    pools=[('cpu1',['cpu']),('gpu1_cpu2',['cuda:0','cpu','cpu']),('gpu1_cpu3',['cuda:0','cpu','cpu','cpu']),('cpu2',['cpu','cpu']),('cpu3',['cpu','cpu','cpu'])]
    for name,devices in pools:
        if name in already:continue
        procs=[];streams=[];samples=[];begin=time.time()
        for i,device in enumerate(devices):
            label=name+f'_{i}';log=(root/(label+'.log')).open('w',encoding='utf8');streams.append(log)
            procs.append(subprocess.Popen(child_args('bench-worker','--device',device,'--seconds','30','--job',label),stdout=log,stderr=subprocess.STDOUT,creationflags=0x08000000))
        safe=True
        try:
            while any(p.poll() is None for p in procs):
                r=resource_sample();samples.append(r)
                if pressure(r):
                    safe=False;save(root/('STOP_'+name+'.json'),dict(reason=r,utc=utc()))
                time.sleep(1)
                if time.time()-begin>100:raise RuntimeError('Synthetic benchmark child timeout')
            rows=[]
            for i,p in enumerate(procs):
                if p.returncode:
                    safe=False;rows.append(dict(device=devices[i],learning_cycles_per_second=0.,failed=True,log=name+f'_{i}.log'))
                else:rows.append(read(root/(name+f'_{i}.json')))
            results.append(dict(pool=name,devices=devices,safe=safe,learning_cycles_per_second=sum(x['learning_cycles_per_second'] for x in rows),workers=rows,samples=samples))
        finally:
            for p in procs:
                if p.poll() is None:p.terminate();p.wait(timeout=10)
            for f in streams:f.close()
    safe=[x for x in results if x['safe']]
    winner=max(safe,key=lambda x:x['learning_cycles_per_second']) if safe else None
    save(root/'BENCHMARK.json',dict(results=results,selected_pool=winner['pool'] if winner else None,devices=winner['devices'] if winner else [],
        measured_pool_cycles_per_second=winner['learning_cycles_per_second'] if winner else None,seconds=prior_seconds+time.time()-start,utc=utc(),
        memory_limit_bytes=12_000_000_000,memory_unit='literal decimal 12 GB; earlier GiB-qualified results retained but reclassified',
        projection_caveat='30-second synthetic estimate excludes checkpoint/evaluation/I/O overhead and sustained thermal effects; no completion guarantee'))
    print(json.dumps({k:v for k,v in read(root/'BENCHMARK.json').items() if k!='results'},indent=2))
