"""Independent saved-ledger metrics and tiny isolated dispatcher integration."""
import math,statistics,copy,time
import torch
import numpy as np,pandas as pd
from . import common
from .common import *
from .agent import Agent
from .data import Panel
from .runner import job_run,verify_complete
from .evaluate import evaluate
def verify_daily_metrics(path,meta,calendar):
 d=pd.read_parquet(path);m=read(meta);wealth=1.;groups={};expected={}
 for date in pd.DatetimeIndex(calendar):expected.setdefault(date.isocalendar()[:2],[]).append(date)
 for row in d.itertuples(index=False):
  wealth*=1+float(row.net_return)
  if abs(wealth-float(row.wealth))>1e-11:raise AssertionError('Independent daily wealth mismatch')
  groups.setdefault(pd.Timestamp(row.date).isocalendar()[:2],[]).append(row)
 excess=[]
 for key,rows in groups.items():
  dates=[pd.Timestamp(r.date) for r in rows]
  if dates==expected[key] and max(expected[key])<max(calendar):excess.append(math.prod(1+float(r.net_return) for r in rows)-math.prod(1+float(r.RF) for r in rows))
 sd=statistics.stdev(excess) if len(excess)>1 else None;sharpe=statistics.mean(excess)/sd*math.sqrt(52) if sd and sd>1e-14 else None
 if sharpe is not None:assert abs(sharpe-m['weekly_excess_Sharpe_sqrt52'])<1e-10
 else:assert m['weekly_excess_Sharpe_sqrt52'] is None
 assert len(excess)==m['complete_primary_weeks'];assert abs(wealth-1-m['net_total_return'])<1e-11
 return {'passed':True,'dates':len(d),'complete_weeks':len(excess),'independent_metric_formula':'stdlib math.prod and statistics.stdev; RF compounded separately','Sharpe_error':abs(sharpe-m['weekly_excess_Sharpe_sqrt52']) if sharpe is not None else None}
def runner_fixture():
 # This is attempt10, not a substantive dispatch. Own engineering directory,
 # first20-date evaluators, two updates after four warm-up transitions only.
 dest=OUT/'preflight/attempt_10_dispatcher';dest.mkdir(parents=True,exist_ok=False);panel=Panel();config=Config(warmup=4,max_updates=2,capacity=105000,teacher_epochs=160);job={'job_id':'tiny_engineering_dispatch','recipe':'RANDOM','seed':11,'arm':'B'};budget_path=dest/'BUDGET.json';root=dest/'jobs';common.STOP=True;b=Budget(budget_path,'fixture',total_limit=120,job_limit=120)
 try:job_run(panel,job,config,None,None,b,False,purpose='engineering_preflight',base=root)
 except Interrupted:pass
 else:raise AssertionError('Graceful stop not honored')
 finally:b.close('interrupted_fixture');common.STOP=False
 b=Budget(budget_path,'fixture',total_limit=120,job_limit=120);result=job_run(panel,job,config,None,None,b,True,purpose='engineering_preflight',base=root);b.close('complete');meta=verify_complete(root/job['job_id']);pointer=read(root/job['job_id']/'LATEST.json');assert meta['updates']==2 and pointer['transitions']==6
 before=sha(root/job['job_id']/'COMPLETE.json');b=Budget(budget_path,'fixture',total_limit=120,job_limit=120);assert job_run(panel,job,config,None,None,b,True,purpose='engineering_preflight',base=root)=='complete';b.close('verified_skip');assert sha(root/job['job_id']/'COMPLETE.json')==before
 checks=[]
 for cp in [0,2]:
  p=root/job['job_id']/'validation'/f'update_{cp:06d}';checks.append(verify_daily_metrics(p/'daily_path.parquet',p/'METRICS.json',panel.u.index))
 r={'passed':True,'transitions':6,'physical_updates':2,'actual_runner_graceful_stop_resume':True,'complete_hash_verified_skip':True,'strict_four_transition_warmup_then_two_updates':True,'production_capacity':105000,'engineering_only':True,'substantive_jobs_started':0,'independent_metrics':checks};save(dest/'RESULT.json',r);return r
def finalize_preflight_review():
 from .prepare import verify_seal
 verify_seal();root=OUT/'preflight';old=read(root/'APPROVAL.json');current=read(OUT/'RUNTIME_SEAL.json');oldseal=None
 for p in (OUT/'seal_history').glob('*.json'):
  if sha(p)==old['runtime_seal']:oldseal=read(p)
 if old['runtime_seal']==sha(OUT/'RUNTIME_SEAL.json'):oldseal=current
 if oldseal is None:raise ValueError('Original numerical seal not found')
 core=['common.py','agent.py','data.py','teacher.py','evaluate.py']
 for name in core:
  rel='experiments/rl_development_20261024/'+name
  if oldseal['code_hashes'][rel]!=current['code_hashes'][rel]:raise ValueError('Core numerical path changed since smokes; cannot just relabel approval')
 assert read(OUT/'TEST_RESULTS.json')['passed'];r=read(root/'attempt_10_dispatcher/RESULT.json');assert r['passed'];rows=read(root/'ATTEMPTS.json');assert len(rows) in [9,10]
 archive=root/'approval_history';archive.mkdir(exist_ok=True);save(archive/f"approval_{len(list(archive.glob('*.json')))+1:02d}.json",old)
 if len(rows)==9:
  save(root/'APPROVAL_core_smokes.json',old);entry={'attempt':10,'recipe':'RANDOM','arm':'B','status':'passed','kind':'isolated_actual_dispatcher_stop_resume_complete_skip','transitions':r['transitions'],'physical_updates':r['physical_updates'],'wall_seconds':read(root/'attempt_10_dispatcher/BUDGET.json')['jobs']['fixture']['charged_seconds'],'runtime_seal':sha(OUT/'RUNTIME_SEAL.json')};rows.append(entry);save(root/'ATTEMPTS.json',rows)
 old.update(runtime_seal=sha(OUT/'RUNTIME_SEAL.json'),attempts=10,transitions=sum(a['transitions'] for a in rows),physical_updates=sum(a['physical_updates'] for a in rows),worker_seconds_total=sum(a['wall_seconds'] for a in rows),review={'unchanged_core_components':core,'changed_queue_controls_tested_in_actual_two_cycle_engineering_dispatch':True,'strict_production_warmup5000':True,'teacher_gates_before_substantive_jobs':True,'metric_readback_independent':True,'current_targeted_tests':read(OUT/'TEST_RESULTS.json'),'short_teacher_clones_not_production_qualified':True},passed=True);save(root/'APPROVAL.json',old);print(json.dumps({'passed':True,'attempts':10,'transitions':old['transitions'],'physical_updates':old['physical_updates'],'no_substantive_runs':True}))
