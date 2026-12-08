from __future__ import annotations
import os, argparse
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
import numpy as np
import pandas as pd
from .core import *
from .environment import evaluate_policy, RevisionEnv
from .statistics import portfolio_metrics,paired_inference,annual_and_loyo_contrasts
from experiments.final_methodology_run.panel_env import build_panel,ensemble_actions,PortfolioEnv,effective_to_action
from experiments.final_methodology_run.evaluation import load_actor,act

def ensemble_fn(cell,seed,historical=False):
    run=HIST/'runs'/f'Q0__{cell}__seed{seed}' if historical or cell=='R0' else OUT/'runs'/f'{cell}__seed{seed}'
    actors=[load_actor(run/f'actor_step_{s:06d}.pt',torch.device('cuda' if torch.cuda.is_available() else 'cpu')) for s in ENSEMBLE]
    return lambda obs,i:ensemble_actions([act(a,obs) for a in actors])

def save_path(folder,name,d,w,targets=None):
    folder.mkdir(parents=True,exist_ok=True)
    d.to_parquet(folder/f'{name}__daily.parquet',index=False);w.to_parquet(folder/f'{name}__weekly.parquet',index=False)
    if targets is not None:np.save(folder/f'{name}__actions.npy',targets)

def early_historical():
    data,stage=load_historical();panel=build_panel(data,stage,write_timing=False);panel['X']=np.zeros((len(panel['B']),17),np.float32)
    rows=[];infer=[];years=[];equiv=[]
    folder=OUT/'historical_timing'
    for partition in ('validation','test'):
        paths={}
        for clock in ('T0','T1'):
            for cell in ('R0','R1'):
                strategy=f'historical_{cell}_{clock}';paths[strategy]={}
                for seed in SEEDS:
                    fn=ensemble_fn(cell,seed,True);d,w,a=evaluate_policy(panel,partition,cell,strategy,fn,10,clock)
                    save_path(folder,f'{strategy}_seed{seed}__{partition}',d,w,a);paths[strategy][seed]=d
                    rows.append(dict(cell=cell,seed=seed,partition=partition,clock=clock,**portfolio_metrics(d,w)))
                    if clock=='T0':
                        old=pd.read_parquet(HIST/'paths'/f'Q0_{cell}_seed{seed}_ensemble__{partition}__daily.parquet')
                        err=float(np.max(np.abs(d.net_return.to_numpy()-old.net_return.to_numpy())))
                        if err>1e-12:raise RuntimeError(f'T0 reconstruction changed {cell} {seed}: {err}')
                        equiv.append(dict(cell=cell,seed=seed,partition=partition,T0_net_return_max_abs_error=err))
        contrasts={f'R1-R0_{clock}':(f'historical_R1_{clock}',f'historical_R0_{clock}') for clock in ('T0','T1')}
        for cell in ('R0','R1'):contrasts[f'{cell}_T1-T0']=(f'historical_{cell}_T1',f'historical_{cell}_T0')
        out=paired_inference(paths,contrasts,seed=20261002,seed_time=True);out['partition']=partition;infer.append(out)
        out=annual_and_loyo_contrasts(paths,contrasts);out['partition']=partition;years.append(out)
    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False);pd.concat(infer).to_csv(folder/'bootstrap.csv',index=False);pd.concat(years).to_csv(folder/'annual_loyo.csv',index=False)
    write_json(folder/'T0_equivalence.json',dict(passed=True,rows=equiv))
    # Genuine R0 equivalence: panel arrays, starting state, named RNG and all transitions match.
    from .signal import build_corrected
    _,corrected=build_corrected(write=False);cp=build_panel(data,corrected,write_timing=False);cp['X']=corrected['x'].astype(np.float32)
    checks=[]
    for seed in SEEDS:
        old=PortfolioEnv(panel,'R0',seed);new=RevisionEnv(cp,'R0',seed);np.testing.assert_array_equal(old.reset(),new.reset());rng=np.random.default_rng(seed)
        for i in range(104):
            a=np.r_[rng.dirichlet(np.ones(13)),rng.uniform()]
            o,r,t,tr,info=old.step(a);no,nr,nt,ntr,ni=new.step(a)
            np.testing.assert_array_equal(o,no)
            if r!=nr or (t,tr)!=(nt,ntr):raise RuntimeError('R0 reward/boundary mismatch')
            for key in ('gross','net','target','pretrade','daily_weights'):np.testing.assert_array_equal(info[key],ni[key])
            if t or tr:np.testing.assert_array_equal(old.reset(),new.reset())
        checks.append(dict(seed=seed,transitions=104,observations_rewards_reset_streams_exact=True))
    for key in ('B','returns','rf','starts','ends'):
        np.testing.assert_array_equal(panel[key],cp[key])
    for key in panel['partitions']:np.testing.assert_array_equal(panel['partitions'][key],cp['partitions'][key])
    teacher=HIST/'teacher/common_training_teacher.pt';teacher_meta=json.loads((HIST/'teacher/teacher_complete.json').read_text())
    if digest(teacher)!=teacher_meta['sha256']:raise RuntimeError('teacher hash')
    write_json(OUT/'R0_reuse_gate.json',dict(passed=True,array_contracts_exact=['B','returns','rf','starts','ends','partition_ids'],teacher_sha=digest(teacher),checks=checks,initialization='reuse exact historical checkpoints; new cells use same teacher and SACSpec named streams',historical_T0_paths_reproduced=True))
    registry=json.loads((OUT/'run_registry.json').read_text())
    for row in registry['jobs']:
        if row['cell']=='R0':row.update(status='reused_verified',gradient_steps=100000,source=f'outputs/final_methodology_run/runs/Q0__R0__seed{row["seed"]}')
    write_json(OUT/'run_registry.json',registry)
    print(pd.DataFrame(rows).groupby(['partition','clock','cell']).weekly_excess_sharpe.mean().to_string())

def completed_cells():
    return [cell for cell in CELLS if cell=='R0' and (OUT/'R0_reuse_gate.json').exists() or cell!='R0' and all((OUT/'runs'/f'{cell}__seed{s}'/'run_complete.json').exists() for s in SEEDS)]

def export_existing_behavior():
    """Summarize saved own-path distributions without rerunning an actor."""
    import re
    folder=OUT/'corrected_RL';rows=[]
    for path in sorted(folder.glob('*_10bp_T0__*__daily.parquet')):
        match=re.match(r'(R0|R1|RX0|RX1)_seed(\d+)_10bp_T0__(validation|test)__daily',path.stem)
        if not match:continue
        cell,seed,partition=match.groups();seed=int(seed)
        d=pd.read_parquet(path);w=pd.read_parquet(path.with_name(path.name.replace('__daily','__weekly')))
        for source,variables in [(d,('risky_exposure','cash_weight','weight_VUSTX','normalized_risky_hhi','effective_weight_hhi')),(w,('turnover','cost_fraction'))]:
            for variable in variables:
                values=source[variable].dropna().to_numpy()
                rows.append(dict(cell=cell,seed=seed,partition=partition,variable=variable,observations=len(values),mean=float(values.mean()) if len(values) else None,sd=float(values.std(ddof=1)) if len(values)>1 else None,p05=float(np.quantile(values,.05)) if len(values) else None,median=float(np.median(values)) if len(values) else None,p95=float(np.quantile(values,.95)) if len(values) else None))
    if rows:pd.DataFrame(rows).to_csv(folder/'behavior_distributions.csv',index=False)

def corrected():
    from .signal import build_corrected
    data,stage=build_corrected(write=False);panel=build_panel(data,stage,write_timing=False);panel['X']=stage['x'].astype(np.float32)
    cells=completed_cells();folder=OUT/'corrected_RL';rows=[];bootstrap=[];annual=[];construction=[];training_exposure={};behavior=[]
    for cell in cells:
        for seed in SEEDS:
            td,tw,ta=evaluate_policy(panel,'training',cell,cell,ensemble_fn(cell,seed),10,'T0')
            training_exposure[cell,seed]=float(ta[:,13].mean())
            save_path(folder,f'{cell}_seed{seed}_training_reference',td,tw,ta)
    write_json(folder/'constant_exposure_fit.json',dict(fit_partition='training',definition='mean deterministic ensemble target exposure over complete training decision path; no validation/evaluation outcomes',rows=len(panel['partitions']['training']),values={f'{c}_seed{s}':v for (c,s),v in training_exposure.items()}))
    for partition in ('validation','test'):
        base_paths={}; base_targets={};cost_action_reference={}
        for cost in (0,5,10,25,50):
            paths={}
            for cell in cells:
                paths[cell]={}
                for seed in SEEDS:
                    fn=ensemble_fn(cell,seed);d,w,a=evaluate_policy(panel,partition,cell,cell,fn,cost,'T0');paths[cell][seed]=d
                    save_path(folder,f'{cell}_seed{seed}_{cost}bp_T0__{partition}',d,w,a)
                    rows.append(dict(cell=cell,seed=seed,partition=partition,cost_bp=cost,clock='T0',**portfolio_metrics(d,w)))
                    if cost==10:
                        base_targets[cell,seed]=a
                        for variable in ('risky_exposure','cash_weight','weight_VUSTX','normalized_risky_hhi','effective_weight_hhi'):
                            values=d[variable].dropna().to_numpy()
                            behavior.append(dict(cell=cell,seed=seed,partition=partition,variable=variable,observations=len(values),mean=float(values.mean()) if len(values) else None,sd=float(values.std(ddof=1)) if len(values)>1 else None,p05=float(np.quantile(values,.05)) if len(values) else None,median=float(np.median(values)) if len(values) else None,p95=float(np.quantile(values,.95)) if len(values) else None,zero_exposure_rule='normalized risky HHI missing at risky exposure<=1e-12'))
                        for variable in ('turnover','cost_fraction'):
                            values=w[variable].to_numpy();behavior.append(dict(cell=cell,seed=seed,partition=partition,variable=variable,observations=len(values),mean=float(values.mean()),sd=float(values.std(ddof=1)),p05=float(np.quantile(values,.05)),median=float(np.median(values)),p95=float(np.quantile(values,.95))))
                    if (cell,seed) in cost_action_reference:
                        if not np.array_equal(a,cost_action_reference[cell,seed]):raise RuntimeError('cost path replay not equivalent')
                    else:cost_action_reference[cell,seed]=a
            contrasts={name:(a,b) for name,a,b in [('R1-R0','R1','R0'),('RX1-RX0','RX1','RX0'),('RX0-R0','RX0','R0'),('R1-RX0','R1','RX0'),('RX1-R1','RX1','R1')] if a in paths and b in paths}
            if contrasts:
                result=paired_inference(paths,contrasts,seed=20261002,seed_time=cost==10);result['partition']=partition;result['cost_bp']=cost;result['clock']='T0';bootstrap.append(result)
                if cost==10:result=annual_and_loyo_contrasts(paths,contrasts);result['partition']=partition;annual.append(result)
            if cost==10:base_paths=paths
        timing_paths={}
        for cell in [x for x in ('R0','R1') if x in cells]:
            timing_paths[cell]={}
            for seed in SEEDS:
                d,w,a=evaluate_policy(panel,partition,cell,cell,ensemble_fn(cell,seed),10,'T1');save_path(folder,f'{cell}_seed{seed}_10bp_T1__{partition}',d,w,a);rows.append(dict(cell=cell,seed=seed,partition=partition,cost_bp=10,clock='T1',**portfolio_metrics(d,w)))
                timing_paths[cell][seed]=d
        if 'R1' in timing_paths:
            result=paired_inference(timing_paths,{'R1-R0':('R1','R0')},seed=20261002,seed_time=True);result['partition']=partition;result['cost_bp']=10;result['clock']='T1';bootstrap.append(result)
        if all(x in cells for x in ('R0','R1')):
            for seed in SEEDS:
                a,b=base_targets['R0',seed],base_targets['R1',seed]
                for comp,exp in (('R0','R0'),('R0','R1'),('R1','R0'),('R1','R1')):
                    targets=np.column_stack([(a if comp=='R0' else b)[:,:13],(a if exp=='R0' else b)[:,13]])
                    name=f'{comp}comp_{exp}exp';d,w,_=evaluate_policy(panel,partition,'R0',name,lambda o,i,T=targets:T[i],10,'T0');save_path(folder,f'{name}_seed{seed}__{partition}',d,w)
                    construction.append(dict(name=name,seed=seed,partition=partition,interpretation='retrospective constructed sequence; source previous histories differ',**portfolio_metrics(d,w)))
        for cell in [c for c in ('R0','R1') if c in cells]:
            for seed in SEEDS:
                targets=base_targets[cell,seed].copy();targets[:,13]=training_exposure[cell,seed];name=f'{cell}_train_constant_exposure'
                d,w,_=evaluate_policy(panel,partition,'R0',name,lambda o,i,T=targets:T[i],10,'T0');save_path(folder,f'{name}_seed{seed}__{partition}',d,w)
                construction.append(dict(name=name,seed=seed,partition=partition,training_exposure=training_exposure[cell,seed],interpretation='retrospective source composition; exposure fixed using training policy evaluation only',**portfolio_metrics(d,w)))
    folder.mkdir(exist_ok=True);pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
    if bootstrap:pd.concat(bootstrap).to_csv(folder/'bootstrap.csv',index=False)
    if annual:pd.concat(annual).to_csv(folder/'annual_loyo.csv',index=False)
    if construction:
        constructed=pd.DataFrame(construction);constructed.to_csv(folder/'constructed_metrics.csv',index=False)
        interactions=[]
        for partition in ('validation','test'):
            for seed in SEEDS:
                sub=constructed[constructed.partition.eq(partition)&constructed.seed.eq(seed)].set_index('name')
                names=['R0comp_R0exp','R0comp_R1exp','R1comp_R0exp','R1comp_R1exp']
                if all(n in sub.index for n in names):
                    z=sub.loc[names,'weekly_excess_sharpe'];interaction=float(z.iloc[3]-z.iloc[1]-z.iloc[2]+z.iloc[0])
                    interactions.append(dict(partition=partition,seed=seed,weekly_sharpe_interaction=interaction,original_pair_effect=float(z.iloc[3]-z.iloc[0]),R1_exposure_at_R0_composition=float(z.iloc[1]-z.iloc[0]),R1_composition_at_R0_exposure=float(z.iloc[2]-z.iloc[0]),interpretation='retrospective construction; effects not additive; histories not generated by constructed policies'))
        if interactions:pd.DataFrame(interactions).to_csv(folder/'constructed_interactions.csv',index=False)
    if behavior:pd.DataFrame(behavior).to_csv(folder/'behavior_distributions.csv',index=False)
    write_json(folder/'completion.json',dict(completed_five_seed_cells=cells,pending_cells=[x for x in CELLS if x not in cells],cost_grid_frozen_policy=True,all_actors_observe_previous_executed_ensemble_target=True))

def main():
    p=argparse.ArgumentParser();p.add_argument('--early-historical',action='store_true');p.add_argument('--corrected',action='store_true');p.add_argument('--behavior-from-paths',action='store_true');a=p.parse_args()
    if a.early_historical:early_historical()
    if a.corrected:corrected()
    if a.behavior_from_paths:export_existing_behavior()

if __name__=='__main__':main()
