"""At most12 isolated attempts; only training-data transitions, synthetic evaluation."""
import copy
import dataclasses
import subprocess
import sys
import time
import traceback
from unittest import mock
import numpy as np
import torch
from . import common
from .common import *
from .agent import Agent,checkpoint,load_checkpoint,atomic_torch,tensor_hash
from .environment import Panel
from .fixtures import SyntheticPanel
from .evaluate import evaluate
from .diagnostics import equal
from . import runner

PURPOSE='engineering_preflight'

def record(loop,rec):
    loop['transitions']+=1;loop['chunk_resets']+=int(rec['truncated'])
    loop['date_counts'][rec['date']]=loop['date_counts'].get(rec['date'],0)+1

def advance(agent,env,obs,loop,budget):
    obs,rec=runner.transition(agent,env,obs,budget);record(loop,rec)
    budget.before(updates=1);stats=agent.update()
    return obs,{'transition':rec,'stats':stats,'debug':copy.deepcopy(agent.last_update_debug)}

def config_from_dict(value):
    kwargs={f.name:value[f.name] for f in dataclasses.fields(Config)}
    kwargs['hidden']=tuple(kwargs['hidden'])
    return Config(**kwargs)

def continuation(path):
    dest=pathlib.Path(path);cfg=config_from_dict(read(dest/'CONFIG.json'))
    saved=torch.load(dest/'resume_start.pt',map_location='cpu',weights_only=False)
    ident=saved['identity'];panel=Panel();agent=Agent(11,cfg);agent.capture_debug=True
    env=panel.environment('B',11,cfg.chunk)
    obs,loop=load_checkpoint(dest/'resume_start.pt',ident,agent,env,PURPOSE)
    budget=preflight_budget(dest.name);branch=[]
    try:
        for _ in range(10):obs,rec=advance(agent,env,obs,loop,budget);branch.append(rec)
        expected=torch.load(dest/'resume_expected.pt',map_location='cpu',weights_only=False)
        equal(branch,expected['branch']);equal(agent.state(),expected['agent'])
        equal(env.state(),expected['env']);equal(obs,expected['obs']);equal(loop,expected['loop'])
        save(dest/'FRESH_PROCESS_CHECK.json',{'passed':True,'continuation_cycles':10,'tolerance':0,
             'replay_wrapped':True,'crosses_chunk_boundary':True,
             'actions_replay_indices_targets_losses_parameters_optimizers_RNG_environment_counters_exact':True})
    finally:budget.close('CONTINUATION_COMPLETE')

def worker(key,recipe,arm):
    dest=OUT/'preflight'/key;dest.mkdir(parents=True,exist_ok=False)
    panel=Panel();cfg=engineering_config(recipe)
    if recipe=='R0' and arm=='B':cfg=dataclasses.replace(cfg,capacity=128,warmup=47)
    save(dest/'CONFIG.json',cfg.dictionary())
    teacher=None
    if cfg.initialization=='COMMON_TEACHER':
        bridge=read(OUT/'TEACHER_REUSE_CERTIFICATE.json')['bridges'][0]
        teacher=torch.load(ROOT/bridge['path'],map_location='cpu',weights_only=False)['actor']
    agent=Agent(11,cfg,teacher);agent.capture_debug=True
    env=panel.environment(arm,11,cfg.chunk);obs=env.reset();loop=runner.new_loop()
    initial={name:tensor_hash(getattr(agent,name).state_dict()) for name in ('actor','q1','q2')}
    ident=runner.identity(panel,{'job_id':key,'recipe':recipe,'seed':11,'arm':arm},cfg,PURPOSE)
    budget=preflight_budget(key);start=time.perf_counter();closed=False
    try:
        while agent.updates<100:
            obs,rec=runner.transition(agent,env,obs,budget);record(loop,rec)
            if loop['transitions']>cfg.warmup:
                budget.before(updates=1);agent.update()
        checks={}
        if recipe=='R0' and arm=='B':
            checkpoint(dest/'resume_start.pt',ident,agent,env,obs,loop,PURPOSE)
            branch=[]
            for _ in range(10):obs,rec=advance(agent,env,obs,loop,budget);branch.append(rec)
            expected={'branch':branch,'agent':agent.state(),'env':env.state(),'obs':obs.copy(),'loop':copy.deepcopy(loop)}
            atomic_torch(dest/'resume_expected.pt',expected)
            clone=Agent(11,cfg);clone.capture_debug=True;env2=panel.environment(arm,11,cfg.chunk)
            obs2,loop2=load_checkpoint(dest/'resume_start.pt',ident,clone,env2,PURPOSE)
            before=clone.state();global_rng=torch.get_rng_state().clone()
            evaluate(SyntheticPanel(),clone.actor.state_dict(),arm,purpose=PURPOSE)
            equal(before,clone.state());equal(global_rng,torch.get_rng_state())
            second=[]
            for _ in range(10):obs2,rec=advance(clone,env2,obs2,loop2,budget);second.append(rec)
            equal(branch,second);equal(expected['agent'],clone.state());equal(expected['env'],env2.state())
            equal(expected['obs'],obs2);equal(expected['loop'],loop2)
            for field in ('arm','recipe','seed','data_signature','config','teacher_sha256'):
                wrong=copy.deepcopy(ident);wrong[field]='wrong'
                try:load_checkpoint(dest/'resume_start.pt',wrong,clone,env2,PURPOSE)
                except ValueError:pass
                else:raise AssertionError('Wrong identity accepted')
            budget.close('MAIN_AND_RELOADED_COMPLETE');closed=True
            result=subprocess.run([sys.executable,'-B','-m','experiments.rl_calibration_20261026',
                 'continue-preflight','--path',str(dest)],cwd=ROOT,capture_output=True,text=True,timeout=120)
            (dest/'fresh_stdout.log').write_text(result.stdout,encoding='utf-8')
            (dest/'fresh_stderr.log').write_text(result.stderr,encoding='utf-8')
            if result.returncode:raise RuntimeError('Fresh-process exact continuation failed')
            checks={'fresh_process_exact':True,'synthetic_evaluation_insertion_exact':True,
                    'wrong_arm_recipe_seed_data_config_teacher_rejected':True}
        if not closed:budget.close('COMPLETE');closed=True
        ledger=read(OUT/'preflight/BUDGET.json')['jobs'][key]
        checkpoint(dest/'final_engineering.pt',ident,agent,env,obs,loop,PURPOSE)
        save(dest/'RESULT.json',{'passed':True,'recipe':recipe,'arm':arm,'main_updates':100,
             'physical_updates_upper':ledger['physical_updates_upper'],
             'physical_transitions_upper':ledger['physical_transitions_upper'],
             'charged_seconds':ledger['charged_seconds'],'body_wall_seconds':time.perf_counter()-start,
             'initial_network_hashes':initial,'checks':checks,'last_update':agent.last_update_debug,
             'optional_weight_norms':{'actor_X':float(agent.actor.trunk[0].weight[:,17:34].detach().norm()),
                                      'actor_z':float(agent.actor.trunk[0].weight[:,45].detach().norm())},
             'real_validation_rollouts':0,'teacher_fits':0,'engineering_only':True})
        print('Passed',key,recipe,arm,ledger['physical_updates_upper'],'physical cycles',flush=True)
    except BaseException as error:
        if not closed:
            try:budget.close('FAILED')
            except BaseException:pass
        save(dest/'FAILURE.json',{'error':repr(error),'traceback':traceback.format_exc(),'utc':utc()})
        raise

def dispatcher_fixture(key):
    dest=OUT/'preflight'/key;dest.mkdir(parents=True,exist_ok=False)
    panel=Panel();synthetic=SyntheticPanel()
    cfg=dataclasses.replace(Config('R25'),warmup=4,max_updates=2)
    job={'job_id':'tiny_actual_dispatcher','recipe':'R25','seed':11,'arm':'BXz'}
    base=dest/'jobs';budget=preflight_budget(key);common.STOP=True
    try:runner.job_run(panel,job,cfg,None,budget,False,base=base,purpose=PURPOSE,evaluation_panel=synthetic)
    except Interrupted:pass
    else:raise AssertionError('Stop flag ignored')
    finally:budget.close('INTERRUPTED_FIXTURE');common.STOP=False
    budget=preflight_budget(key)
    try:runner.job_run(panel,job,cfg,None,budget,True,base=base,purpose=PURPOSE,evaluation_panel=synthetic)
    finally:budget.close('COMPLETE')
    meta=runner.verify_complete(base/job['job_id']);before=sha(base/job['job_id']/'COMPLETE.json')
    budget=preflight_budget(key)
    try:
        with mock.patch.object(runner,'Agent',side_effect=AssertionError('Must skip completed job')):
            runner.job_run(panel,job,cfg,None,budget,True,base=base,purpose=PURPOSE,evaluation_panel=synthetic)
    finally:budget.close('VERIFIED_SKIP')
    if before!=sha(base/job['job_id']/'COMPLETE.json') or meta['updates']!=2 or meta['transitions']!=6:
        raise AssertionError('Dispatcher counts or completion modified')
    save(dest/'RESULT.json',{'passed':True,'actual_dispatcher_stop_resume_verified_skip':True,
             'physical_updates_upper':2,'physical_transitions_upper':6,'production_capacity':105000,
             'strict_complete_warmup_then_updates':True,'real_validation_rollouts':0})

def run():
    from .prepare import verify_seal
    verify_seal();root=OUT/'preflight';root.mkdir(exist_ok=True)
    if (root/'APPROVAL.json').exists():
        previous=read(root/'APPROVAL.json')
        if previous['runtime_seal']==sha(OUT/'RUNTIME_SEAL.json') and previous['passed']:
            print('Current sealed preflight approval verified; no more learning.');return
        raise RuntimeError('Stale approval requires diagnosis; no implicit rerun')
    rows=read(root/'ATTEMPTS.json') if (root/'ATTEMPTS.json').exists() else []
    plan=[('R0','B')]+[('R25',a) for a in ARMS]+[('R30','BXz')]+[('T25',a) for a in ARMS]
    for recipe,arm in plan+[('dispatcher','BXz')]:
        if any(r['recipe']==recipe and r['arm']==arm and r['status']=='PASSED' for r in rows):continue
        if rows and rows[-1]['status']!='PASSED':raise RuntimeError('Shared failure: diagnose and record explicit amendment before retry')
        if len(rows)>=12:raise BudgetExceeded('12-attempt integration ceiling')
        key=f'attempt_{len(rows)+1:02d}'
        entry={'attempt':len(rows)+1,'key':key,'recipe':recipe,'arm':arm,'status':'STARTED','utc':utc(),
               'runtime_seal':sha(OUT/'RUNTIME_SEAL.json')}
        rows.append(entry);save(root/'ATTEMPTS.json',rows)
        if recipe=='dispatcher':
            try:dispatcher_fixture(key);entry['status']='PASSED'
            except BaseException as error:
                entry.update(status='FAILED',error=repr(error));save(root/'ATTEMPTS.json',rows);raise
        else:
            result=subprocess.run([sys.executable,'-B','-m','experiments.rl_calibration_20261026',
                'worker-preflight','--path',key,'--recipe',recipe,'--arm',arm],cwd=ROOT,
                capture_output=True,text=True,timeout=120)
            (root/f'{key}_stdout.log').write_text(result.stdout,encoding='utf-8')
            (root/f'{key}_stderr.log').write_text(result.stderr,encoding='utf-8')
            entry['status']='PASSED' if result.returncode==0 else 'FAILED';entry['exit_code']=result.returncode
        save(root/'ATTEMPTS.json',rows)
        if entry['status']!='PASSED':raise RuntimeError('Preflight failure: stopped before other arms')
        print('Preflight passed:',key,recipe,arm,flush=True)
    # Match paired initial networks wherever all four arms are covered.
    for recipe in ('R25','T25'):
        same=[read(root/r['key']/'RESULT.json') for r in rows if r['recipe']==recipe]
        for r in same[1:]:equal(same[0]['initial_network_hashes'],r['initial_network_hashes'])
    budget=read(root/'BUDGET.json');jobs_=budget['jobs']
    updates=sum(r['physical_updates_upper'] for r in jobs_.values())
    transitions=sum(r['physical_transitions_upper'] for r in jobs_.values())
    seconds=sum(r['charged_seconds'] for r in jobs_.values())
    if updates>3600 or transitions>12000 or seconds>1200:raise BudgetExceeded('Preflight cumulative ceiling')
    save(root/'APPROVAL.json',{'passed':True,'runtime_seal':sha(OUT/'RUNTIME_SEAL.json'),
             'attempts':len(rows),'physical_updates':updates,'environment_transitions':transitions,
             'charged_active_seconds':seconds,'real_validation_rollouts':0,'teacher_fits':0,
             'coverage':'R25 and T25 all four arms; R0/B exact wrapped-replay/chunk-crossing branches; R30/BXz; actual dispatcher fixture',
             'fresh_process_tolerance':0,'user_queue_launched':False})
    preparation=read(OUT/'PREPARATION_STATE.json');preparation['preflight']='PASSED';save(OUT/'PREPARATION_STATE.json',preparation)
    print('Preflight complete:',updates,'physical cycles,',transitions,'transitions;',seconds,'active seconds.')
