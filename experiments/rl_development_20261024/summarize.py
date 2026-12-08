"""Read saved evidence only; safe partial results after interruption."""
import pathlib
from .common import *
def summarize():
 import pandas as pd
 registry=read(OUT/'PILOT_REGISTRY.json')['jobs'];rows=[];jobs_status=[];pilot=OUT/'pilot'
 for job in registry:
  dest=pilot/'jobs'/job['job_id'];status=read(dest/'JOB_STATUS.json') if (dest/'JOB_STATUS.json').exists() else {'status':'NOT_RUN','updates':0};jobs_status.append({**job,**status})
  for count in CHECKPOINTS:
   p=dest/'validation'/f'update_{count:06d}'/'METRICS.json'
   if p.exists():rows.append({'job_id':job['job_id'],'recipe':job['recipe'],'seed':job['seed'],'arm':job['arm'],'checkpoint_update':count,**read(p),'evaluation_complete':(p.parent/'COMPLETE.json').exists()})
 frame=pd.DataFrame(rows);frame.to_csv(OUT/'PILOT_CHECKPOINT_SUMMARY.csv',index=False);save(OUT/'PILOT_JOB_STATUS.json',jobs_status);complete=sum(r['status']=='COMPLETE' for r in jobs_status);comparisons=[]
 for recipe in RECIPES:
  for seed in SEEDS:
   for checkpoint_count in CHECKPOINTS:
    lookup={r['arm']:r for r in rows if r['recipe']==recipe and r['seed']==seed and r['checkpoint_update']==checkpoint_count and r['evaluation_complete']}
    for label,a,b in [('Bz_minus_B','Bz','B'),('BXz_minus_BX','BXz','BX')]:
     pair={'recipe':recipe,'seed':seed,'checkpoint_update':checkpoint_count,'contrast':label,'pair_complete':a in lookup and b in lookup,'Sharpe_increment':None}
     if pair['pair_complete']:
      av,bv=[lookup[x]['weekly_excess_Sharpe_sqrt52'] for x in [a,b]];pair['Sharpe_increment']=av-bv if av is not None and bv is not None else None
     comparisons.append(pair)
 pd.DataFrame(comparisons).to_csv(OUT/'PILOT_INFORMATION_CONTRASTS.csv',index=False)
 init=[]
 for seed in SEEDS:
  for arm in ARMS:
   for cp in CHECKPOINTS:
    pair={r['recipe']:r for r in rows if r['seed']==seed and r['arm']==arm and r['checkpoint_update']==cp and r['evaluation_complete']};entry={'seed':seed,'arm':arm,'checkpoint_update':cp,'pair_complete':all(x in pair for x in RECIPES),'COMMON_TEACHER_minus_RANDOM_Sharpe':None}
    if entry['pair_complete']:
     a,b=[pair[x]['weekly_excess_Sharpe_sqrt52'] for x in ['COMMON_TEACHER','RANDOM']];entry['COMMON_TEACHER_minus_RANDOM_Sharpe']=a-b if a is not None and b is not None else None
    init.append(entry)
 pd.DataFrame(init).to_csv(OUT/'PILOT_INITIALIZATION_CONTRASTS.csv',index=False)
 references=[]
 for p in sorted((pilot/'benchmarks').glob('*/METRICS.json')):references.append({'benchmark':p.parent.name,**read(p)})
 pd.DataFrame(references).to_csv(OUT/'PILOT_BENCHMARK_SUMMARY.csv',index=False);ref={r['benchmark']:r for r in references};cinc={}
 for label,a,b in [('C1_minus_C0','cash_C1','cash_C0'),('C1_minus_Cmean','cash_C1','cash_Cmean')]:
  if a in ref and b in ref:
   av,bv=[ref[x]['weekly_excess_Sharpe_sqrt52'] for x in [a,b]];cinc[label]=av-bv if av is not None and bv is not None else None
 save(OUT/'PILOT_CONVENTIONAL_INCREMENTS.json',cinc);status='COMPLETE' if complete==16 else 'PARTIAL' if rows or (pilot/'QUEUE_STATUS.json').exists() else 'NOT RUN';budget=read(pilot/'BUDGET.json') if (pilot/'BUDGET.json').exists() else {'jobs':{}};time_used=sum(v['charged_seconds'] for v in budget['jobs'].values());physical=sum(v['physical_updates_upper'] for v in budget['jobs'].values());logical=sum(int(j.get('updates',0)) for j in jobs_status)
 text=f'# WO-006 pilot results — {status}\n\nDevelopment only: fit≤2013, validation2014–2018. No final-period fitting/evaluation. Generated from saved files; no training is launched by summarization.\n\nCompleted jobs: **{complete}/16**. Logical saved updates: **{logical:,}/800,000**. Physical update upper count including repeated work/reservations: **{physical:,}**. Charged active wall: **{time_used/3600:.3f}/12 hours**; abrupt-stop reservations are conservative and may exceed exact work. No automatic budget extension/retry.\n\n'
 text+='| Recipe | Seed | Arm | Status | Saved updates |\n|---|---:|---|---|---:|\n'+'\n'.join(f"| {j['recipe']} | {j['seed']} | {j['arm']} | {j['status']} | {j.get('updates',0)} |" for j in jobs_status)+'\n\n'
 text+='## Prespecified50k results and baseline health\n\n'
 chosen=[r for r in rows if r['checkpoint_update']==50000 and r['evaluation_complete']]
 if not chosen:text+='No50k results exist yet. No recipe or information advantage is established. Missing/failed pairs remain missing.\n\n'
 else:
  text+='| Recipe | Seed | Arm | Net return | Weekly excess Sharpe | Excess vol | Max drawdown | Mean cash |\n|---|---:|---|---:|---:|---:|---:|---:|\n'
  for r in chosen:text+=f"| {r['recipe']} | {r['seed']} | {r['arm']} | {r['net_total_return']:.6f} | {r['weekly_excess_Sharpe_sqrt52']} | {r['weekly_excess_vol_sqrt52']:.6f} | {r['max_daily_drawdown']:.6f} | {r['mean_cash']:.6f} |\n"
  text+='\n'
 text+='All checkpoints0/5k/10k/25k/50k are in PILOT_CHECKPOINT_SUMMARY.csv, with complete-week masks/boundary exclusions and full daily/decision paths under pilot/jobs. Intermediate checkpoints diagnose learning length; none replaces the prespecified50k comparison. Initializations and every arm/seed are retained. Undefined Sharpe remains null.\n\n'
 text+='## Information increments and initialization\n\nPILOT_INFORMATION_CONTRASTS.csv contains every checkpoint/seed/recipe B+z−B and B+X+z−B+X pair, explicitly marking missing pairs. PILOT_INITIALIZATION_CONTRASTS.csv contains common-teacher−random comparisons with the same missing-pair discipline. No automatic winner/final recipe is selected.\n\n'
 text+='Conventional development increments (same weekly metric): '+json.dumps(cinc)+'. Compare an RL within-method increment to the conventional within-method increment only as descriptive development evidence. Absolute RL-versus-conventional performance levels do not identify the second contribution.\n\n'
 text+='## Diagnostics and next review\n\nEach job saves training_diagnostics.csv: financial reward/TD/Q scales, entropy/temperature and their ratios, losses/gradients, deterministic/stochastic action diagnostics, exposure/concentration, coverage/replay draws/chunk resets, runtime/memory and all finite failures. Zero-update and final actions provide baseline health; inspect B/BX learning as carefully as treated arms. Repeated transitions do not add unique dates. Teacher imitation history/errors/labels and stochastic exploration are in pilot/teachers. Benchmarks and frozen paths are in pilot/benchmarks, with definitions and weekly masks.\n\n'
 text+='Failed/incomplete evidence is retained in job statuses/FAILED.json and queue FAILURES.jsonl. This report is partial until every registered pair/checkpoint is complete. Two paired seeds and a selected2014–2018 development sample provide diagnostic evidence, not final uncertainty or significance. Historical summarization is part of the HMM treatment; no independent-information or universal history-aware superiority claim.\n\nReturn this report plus the saved evidence to analysis. Adequate tuning is still required; see NEXT_TUNING_PLAN.md. Do not automatically refit2019, evaluate2020–2026, add ensembles/placebos/PPO/TD3, or choose the checkpoint/recipe with the largest treatment gap.\n'
 atomic_bytes(OUT/'WO-006_PILOT_RESULTS.md',text.encode());return {'status':status,'complete_jobs':complete,'logical_updates':logical,'physical_upper':physical,'active_seconds':time_used}
