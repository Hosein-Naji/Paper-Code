"""Bounded fresh SAC matrix, exact snapshots, and technical profiling."""
from __future__ import annotations
import os, time, argparse, traceback
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
import numpy as np
import pandas as pd
from .core import *
from .environment import RevisionEnv
from experiments.final_methodology_run.rl_runtime import spec, agent_state, restore_agent, atomic_torch
from experiments.final_methodology_run.panel_env import build_panel, stream_seeds
from experiments.final_rl_bakeoff.sac_runtime import SAC

TEACHER=HIST/'teacher/common_training_teacher.pt'

def get_panel():
    from .signal import build_corrected
    data,stage=build_corrected(write=False)
    panel=build_panel(data,stage,write_timing=False);panel['X']=stage['x'].astype(np.float32)
    return panel

def fresh_agent(seed):
    agent=SAC(spec(seed)); state=torch.load(TEACHER,map_location=agent.device,weights_only=True)
    key=next(k for k in state if k.endswith('0.weight'))
    if torch.count_nonzero(state[key][:,17:46]):raise RuntimeError('teacher newly active channels not zero')
    agent.actor.load_state_dict(state)
    return agent

def identity(panel,cell,seed):
    files=[Path(__file__),Path(__file__).with_name('environment.py'),ROOT/'experiments/final_methodology_run/rl_runtime.py',ROOT/'experiments/final_rl_bakeoff/sac_runtime.py',ROOT/'experiments/final_methodology_run/panel_env.py']
    contract=dict(protocol_sha=digest(OUT/'candidate_registry.json'),panel=panel['signature'],X_sha=__import__('hashlib').sha256(panel['X'].tobytes()).hexdigest(),teacher_sha=digest(TEACHER),cell=cell,seed=seed,source={str(p.relative_to(ROOT)):digest(p) for p in files})
    return __import__('hashlib').sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest(),contract

def update_registry(cell,seed,status,**details):
    registry=json.loads((OUT/'run_registry.json').read_text(encoding='utf-8'))
    for row in registry['jobs']:
        if row['cell']==cell and row['seed']==seed:row.update(status=status,**details)
    write_json(OUT/'run_registry.json',registry)

def smoke(panel):
    results={}; started=time.perf_counter(); initial=[]
    for cell in CELLS:
        agent=fresh_agent(11);env=RevisionEnv(panel,cell,11);obs=env.reset(start=0)
        initial.append((cell,{k:v.detach().cpu().clone() for k,v in agent.q1.state_dict().items()}))
        total=0.; truncated=0
        for i in range(600):
            action=agent.act(obs);nxt,reward,t,tr,info=env.step(action);agent.buffer.add(obs,action,reward,nxt,t,tr);total+=reward;truncated+=int(tr)
            obs=env.reset() if t or tr else nxt
        benchmark=time.perf_counter()
        for i in range(100):
            stats=agent.update()
            if not all(np.isfinite(list(stats.values()))):raise RuntimeError('nonfinite smoke loss')
        elapsed=time.perf_counter()-benchmark
        temp=OUT/'smoke'/f'{cell}_state.pt';atomic_torch(temp,dict(agent=agent_state(agent),env=env.state(),obs=obs))
        saved=torch.load(temp,map_location=agent.device,weights_only=False)
        clone=fresh_agent(11);restore_agent(clone,saved['agent']);clone_env=RevisionEnv(panel,cell,11);clone_env.restore(saved['env'])
        np.testing.assert_array_equal(agent.act(obs),clone.act(obs))
        np.testing.assert_array_equal(env._obs(int(env.ids[env.offset+env.ptr])),clone_env._obs(int(clone_env.ids[clone_env.offset+clone_env.ptr])))
        a=agent.update();b=clone.update()
        for key in a:
            if a[key]!=b[key]:raise RuntimeError(f'resume mismatch {key}')
        results[cell]=dict(status='PASS',updates=101,technical_only=True,transitions=600,truncations=truncated,seconds_100_updates=elapsed,projected_seconds_100k_update_only=elapsed*1000,checkpoint_roundtrip_exact=True,losses_finite=True)
        del agent,clone,env,clone_env,saved
        if torch.cuda.is_available():torch.cuda.empty_cache()
    for cell,state in initial[1:]:
        for key,v in initial[0][1].items():
            if not torch.equal(v,state[key]):raise RuntimeError('paired critic initialization mismatch')
    write_json(OUT/'smoke/technical_smoke.json',dict(status='PASS',cells=results,paired_initial_critic_exact=True,elapsed_seconds=time.perf_counter()-started,torch=torch.__version__,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,threads=torch.get_num_threads(),no_performance_selection=True))
    return results

def run_job(panel,cell,seed):
    if cell=='R0':raise RuntimeError('R0 reuse gate must resolve before training; no duplicate baseline')
    run=OUT/'runs'/f'{cell}__seed{seed}';run.mkdir(parents=True,exist_ok=True);run_hash,contract=identity(panel,cell,seed)
    complete=run/'run_complete.json';latest=run/'latest_training_state.pt'
    if complete.exists():
        m=json.loads(complete.read_text(encoding='utf-8'))
        if m['run_hash']!=run_hash or m['gradient_steps']!=100000 or not all(digest(run/n)==h for n,h in m['files'].items()):raise RuntimeError('completed run identity mismatch')
        update_registry(cell,seed,'complete',run_hash=run_hash,gradient_steps=100000);return
    agent=fresh_agent(seed);env=RevisionEnv(panel,cell,seed);obs=env.reset();loop=dict(env_steps=0,elapsed_seconds=0.,history=[],interval={})
    if latest.exists():
        saved=torch.load(latest,map_location=agent.device,weights_only=False)
        if saved['run_hash']!=run_hash:raise RuntimeError('resume identity mismatch')
        restore_agent(agent,saved['agent']);env.restore(saved['env']);obs=saved['obs'];loop=saved['loop']
    write_json(run/'resolved_config.json',contract)
    update_registry(cell,seed,'running',run_hash=run_hash,gradient_steps=agent.gradient_steps,device=str(agent.device))
    started=time.perf_counter()
    def snapshot():
        nonlocal started
        loop['elapsed_seconds']+=time.perf_counter()-started
        atomic_torch(latest,dict(schema='revision_training_state/v1',run_hash=run_hash,agent=agent_state(agent),env=env.state(),obs=obs,loop=loop));started=time.perf_counter()
        write_json(run/'run_status.json',dict(status='RUNNING',cell=cell,seed=seed,gradient_steps=agent.gradient_steps,environment_steps=loop['env_steps'],elapsed_seconds=loop['elapsed_seconds'],run_hash=run_hash))
        update_registry(cell,seed,'running',run_hash=run_hash,gradient_steps=agent.gradient_steps,elapsed_seconds=loop['elapsed_seconds'])
    try:
        while agent.gradient_steps<100000:
            action=agent.act(obs);nxt,reward,t,tr,info=env.step(action);agent.buffer.add(obs,action,reward,nxt,t,tr);loop['env_steps']+=1;obs=env.reset() if t or tr else nxt
            rc=info['components'] or {}
            for k,v in rc.items():loop['interval'][k]=loop['interval'].get(k,0.)+float(v)
            loop['interval']['environment_transitions']=loop['interval'].get('environment_transitions',0)+1
            if agent.buffer.size<agent.spec.learning_starts:continue
            stats=agent.update()
            if not all(np.isfinite(list(stats.values()))):raise RuntimeError('nonfinite loss')
            for k,v in stats.items():loop['interval'][k]=loop['interval'].get(k,0.)+float(v)
            loop['interval']['updates']=loop['interval'].get('updates',0)+1
            if agent.gradient_steps==1000:snapshot()
            if agent.gradient_steps%10000:continue
            nu=max(loop['interval'].get('updates',1),1);nt=max(loop['interval'].get('environment_transitions',1),1)
            loop['history'].append(dict(step=agent.gradient_steps,**{k:float(v/(nt if k in rc or k=='environment_transitions' else nu)) for k,v in loop['interval'].items()}));loop['interval']={}
            atomic_torch(run/f'actor_step_{agent.gradient_steps:06d}.pt',{k:v.detach().cpu() for k,v in agent.actor.state_dict().items()});snapshot()
            print(f'{cell} seed {seed}: {agent.gradient_steps}/100000 updates',flush=True)
        loop['elapsed_seconds']+=time.perf_counter()-started;pd.DataFrame(loop['history']).to_csv(run/'training_trajectory.csv',index=False)
        names=[f'actor_step_{s:06d}.pt' for s in range(10000,100001,10000)]+['training_trajectory.csv']
        write_json(complete,dict(status='COMPLETE',cell=cell,seed=seed,gradient_steps=agent.gradient_steps,environment_steps=loop['env_steps'],elapsed_seconds=loop['elapsed_seconds'],run_hash=run_hash,files={n:digest(run/n) for n in names},streams=stream_seeds(seed),teacher_sha=digest(TEACHER),torch_version=torch.__version__,device=str(agent.device),fresh_teacher_initialization=True))
        update_registry(cell,seed,'complete',run_hash=run_hash,gradient_steps=100000,elapsed_seconds=loop['elapsed_seconds'])
    except BaseException as e:
        snapshot();write_json(run/'failure.json',dict(error=str(e),type=type(e).__name__,traceback=traceback.format_exc(),gradient_steps=agent.gradient_steps,lineage='same identity; resume last exact snapshot'))
        update_registry(cell,seed,'failed_resumable',error=str(e),gradient_steps=agent.gradient_steps);raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--cell',choices=('R1','RX0','RX1'));p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args();panel=get_panel()
    if a.smoke:smoke(panel)
    elif a.cell and a.seed:run_job(panel,a.cell,a.seed)
    else:raise SystemExit('--smoke or --cell CELL --seed SEED required')

if __name__=='__main__':main()
