"""Exactly 48 frozen historical CPU paths, resumable; never new training."""
import torch
import numpy as np
import pandas as pd
from .common import *
from .storage import verify_complete
from .evaluation import evaluate
from .readback import reproduce

def verify_diagnostics(require_all=False):
    result={};registry=read(OUT/'DIAGNOSTICS_REGISTRY.json')
    require=len(registry)==48
    if not require:raise ValueError('Wrong saved diagnostic registry')
    for j in registry:
        dest=OUT/'diagnostics/paths'/j['diagnostic_id']
        for name,digest in j['source_files'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Historical actor source changed')
        if not (dest/'COMPLETE.json').exists():continue
        manifest=verify_complete(dest)
        if manifest['identity']!=identity(j):raise ValueError('Diagnostic identity mismatch')
        independent=reproduce(dest)
        if not independent['passed']:raise ValueError('Diagnostic independent metrics failed')
        result[j['diagnostic_id']]=sha(dest/'COMPLETE.json')
    if require_all and len(result)!=48:raise ValueError(f'Missing diagnostic manifests: {len(result)}/48')
    return result

def identity(j):
    return dict(job=j,origin='WO007 CPU historical; separate from fresh GPU policy',seal=sha(OUT/'RUNTIME_SEAL.json'),start='2014-01-01',end='2018-12-31')

def run(resources):
    from experiments.rl_calibration_20261026.environment import Panel
    panel=Panel();root=OUT/'diagnostics';root.mkdir(exist_ok=True)
    for j in read(OUT/'DIAGNOSTICS_REGISTRY.json'):
        check_stop();dest=root/'paths'/j['diagnostic_id']
        if (dest/'COMPLETE.json').exists():verify_complete(dest);continue
        print('Historical saved-policy diagnostic',j['diagnostic_id'],flush=True)
        save(OUT/'sequence/STATUS.json',dict(status='RUNNING',phase='diagnostics',current=j['diagnostic_id'],utc=utc()))
        source=ROOT/'outputs/rl_calibration_20261026/calibration/jobs'/f"{j['recipe']}__seed{j['seed']}__{j['arm']}"
        states=[torch.load(source/f'actor_{p:06d}.pt',map_location='cpu',weights_only=False)['actor'] for p in j['points']]
        work=Work(root/'WORK.json',j['diagnostic_id'])
        try:evaluate(panel,states,j['arm'],dest,identity(j),band=j['band'],work=work,resources=resources)
        finally:work.close('INTERRUPTED' if __import__(__package__+'.common',fromlist=['STOP']).STOP else 'CLOSED')
        reproduce(dest)
    check_stop();verify_diagnostics(require_all=True);report()

def report():
    rows=[];members=[];independent=[]
    for j in read(OUT/'DIAGNOSTICS_REGISTRY.json'):
        dest=OUT/'diagnostics/paths'/j['diagnostic_id']
        if not (dest/'COMPLETE.json').exists():continue
        verify_complete(dest);m=read(dest/'METRICS.json');independent.append(dict(id=j['diagnostic_id'],**reproduce(dest)))
        dec=pd.read_parquet(dest/'decisions.parquet');targets=np.stack(dec.proposed_effective_target)
        skip=int(dec.skipped_no_order.sum());single=[]
        for point,folder in zip(j['points'],j['original_single_folders']):
            original=read(ROOT/folder/'METRICS.json');value=original['weekly_excess_Sharpe_sqrt52'];single.append(value)
            members.append(dict(diagnostic_id=j['diagnostic_id'],point=point,saved_single_Sharpe=value,diagnostic_Sharpe=m['weekly_excess_sharpe'],
                difference=m['weekly_excess_sharpe']-value if value is not None and m['weekly_excess_sharpe'] is not None else None))
        dispersion=[]
        from experiments.foundation_revision_20261024.accounting import action_to_holdings
        for actions,target in zip(dec.member_actions,targets):dispersion.append(float(np.mean([abs(action_to_holdings(a)-target).sum() for a in actions])))
        rows.append(dict(**{k:j[k] for k in ('diagnostic_id','recipe','seed','arm','band')},points='_'.join(map(str,j['points'])),**m,signals=len(dec),skips=skip,
            expiries=int(dec.expired.sum()),member_mean_L1_from_effective_ensemble=float(np.mean(dispersion)),own_account_feedback=True))
    frame=pd.DataFrame(rows);dest=OUT/'diagnostics/report';dest.mkdir(parents=True,exist_ok=True)
    csv_save(dest/'ALL_48_LEVELS.csv',frame);csv_save(dest/'MEMBER_SINGLE_COMPARISONS.csv',pd.DataFrame(members))
    pairs=[]
    if len(frame):
        for keys,g in frame.groupby(['recipe','band','points'],dropna=False):
            for seed in sorted(g.seed.unique()):
                levels={r.arm:r.weekly_excess_sharpe for r in g.loc[g.seed==seed].itertuples()}
                for a,b in [('Bz','B'),('BX','B'),('Bz','BX'),('BXz','BX')]:
                    if a in levels and b in levels:pairs.append(dict(recipe=keys[0],band=keys[1],points=keys[2],seed=seed,contrast=a+'-'+b,difference=levels[a]-levels[b]))
    csv_save(dest/'PAIRED_EFFECTS.csv',pd.DataFrame(pairs));save(dest/'INDEPENDENT_METRIC_READBACK.json',independent)
    atomic_bytes(dest/'HISTORICAL_DIAGNOSTICS.md',f'# Historical CPU diagnostics\n\nVerified {len(rows)}/48 paths. No selection or sign gate; not pooled with WO008 GPU seeds.\n\nAll levels, paired effects, member feedback, skip/fees and independent daily/weekly readback are linked in this directory. Timing and failures: diagnostics/WORK.json and sequence/failures.jsonl.\n'.encode())
