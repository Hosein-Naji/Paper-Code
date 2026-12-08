#!/usr/bin/env python
"""Iteration-5b Step 0d: usage probing of the regime block on all 30 iter-4 best.pt (tau_s=2).
Permutation importance (val logW + exposure with the regime block time-PERMUTED and FROZEN-at-mean)
and saliency (|d leverage / d regime-dims|). If Delta ~ 0 the agent ignores the regime block ->
explains none~soft. VAL-ONLY."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json
import torch
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rl.panel import build_master_panel
from src.rl.fp import FullPortfolioEnv
from src.rl.train import make_agent, resolve_arm
from src.config import SEEDS

SWEEP = os.path.join(ROOT, 'outputs/sweep_fp1_iter4/sac')
OUT = os.path.join(ROOT, 'outputs/analysis_fp1_iter5b'); os.makedirs(OUT, exist_ok=True)
TAU_S = 2.0
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
panel = build_master_panel(regime_engine='daily', fp_features=True)
arm, env_cls, act_dim = resolve_arm('full_portfolio')
BASE_DIM = env_cls(panel, 'train', 'none', seed=0).obs_dim   # 798; regime block = obs[BASE_DIM:]


def load_agent(variant, seed):
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    ag = make_agent('sac', obs_dim, act_dim, dev, arm, learning_starts=10**9, total_timesteps=1000,
                    alpha_mode='fixed', fixed_alpha=0.003, log_std_max_score=-1.0, log_std_max_lev=-1.0,
                    score_temperature=TAU_S)
    ag.load(os.path.join(SWEEP, f'{variant}_seed{seed}', 'best.pt'), restore_training_state=False)
    return ag, obs_dim


def val_pass(ag, variant, seed, inject=None):
    """inject: None (baseline) | ('perm', order) | ('freeze', meanblock). Replaces obs[BASE_DIM:]."""
    env = FullPortfolioEnv(panel, 'val', variant, seed=seed)
    obs = env.reset(); done = False
    rets, levs, blocks = [], [], []
    step = 0
    while not done:
        blocks.append(obs[BASE_DIM:].copy())
        o = obs.copy()
        if inject is not None and o.shape[0] > BASE_DIM:
            kind, data = inject
            if kind == 'perm':
                o[BASE_DIM:] = data[step % len(data)]
            elif kind == 'freeze':
                o[BASE_DIM:] = data
        a = ag.select_action(o, deterministic=True)
        obs, _, done, info = env.step(a)
        rets.append(info['portfolio_return']); levs.append(info['leverage']); step += 1
    rets = np.array(rets)
    logw = float(np.sum(np.log(np.clip(1 + rets, 1e-6, None))))
    return logw, float(np.mean(levs)), np.array(blocks)


def saliency(ag, variant, obs_block_sample):
    """mean |d leverage / d regime-dim| over sampled val obs."""
    if obs_block_sample.shape[1] <= BASE_DIM:
        return np.nan
    x = torch.tensor(obs_block_sample, dtype=torch.float32, device=dev, requires_grad=True)
    mu, _ = ag.actor.forward(x)
    lev_raw = mu[..., ag.actor.num_assets]              # pre-squash leverage logit
    lev_raw.sum().backward()
    g = x.grad[:, BASE_DIM:].abs().mean().item()
    return float(g)


rows = []
rng = np.random.default_rng(0)
for v in ('soft', 'hard', 'none'):
    for sd in SEEDS:
        if not os.path.exists(os.path.join(SWEEP, f'{v}_seed{sd}', 'best.pt')):
            continue
        ag, obs_dim = load_agent(v, sd)
        base_logw, base_exp, blocks = val_pass(ag, v, sd)
        row = dict(variant=v, seed=sd, base_val_logW=round(base_logw, 3), base_exposure=round(base_exp, 3))
        if obs_dim > BASE_DIM:   # soft / hard have a regime block
            order = blocks[rng.permutation(len(blocks))]
            perm_logw, perm_exp, _ = val_pass(ag, v, sd, inject=('perm', order))
            frz_logw, frz_exp, _ = val_pass(ag, v, sd, inject=('freeze', blocks.mean(0)))
            samp = np.zeros((min(300, len(blocks)), obs_dim), np.float32)
            # reconstruct full obs sample is hard offline; use a fresh baseline rollout's obs via env
            env = FullPortfolioEnv(panel, 'val', v, seed=sd); o = env.reset(); done = False; buf = []
            while not done and len(buf) < 300:
                buf.append(o.copy()); a = ag.select_action(o, deterministic=True); o, _, done, _ = env.step(a)
            sal = saliency(ag, v, np.array(buf))
            row.update(perm_dLogW=round(perm_logw - base_logw, 3), perm_dExp=round(perm_exp - base_exp, 3),
                       freeze_dLogW=round(frz_logw - base_logw, 3), freeze_dExp=round(frz_exp - base_exp, 3),
                       saliency_lev=round(sal, 5))
        else:
            row.update(perm_dLogW=0.0, perm_dExp=0.0, freeze_dLogW=0.0, freeze_dExp=0.0, saliency_lev=np.nan)
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'step0d_usage_probing.csv'), index=False)
pd.set_option('display.width', 220)
print("=== Step 0d usage probing (per seed; Delta = modified - baseline val) ===")
print(df.to_string(index=False))
print("\n=== per-variant mean |Delta| (regime block permuted / frozen) + saliency ===")
agg = df.groupby('variant').agg(
    base_logW=('base_val_logW', 'mean'),
    mean_abs_perm_dLogW=('perm_dLogW', lambda x: np.mean(np.abs(x))),
    mean_abs_freeze_dLogW=('freeze_dLogW', lambda x: np.mean(np.abs(x))),
    mean_abs_perm_dExp=('perm_dExp', lambda x: np.mean(np.abs(x))),
    mean_saliency=('saliency_lev', 'mean')).round(4)
print(agg.to_string())
agg.to_csv(os.path.join(OUT, 'step0d_usage_by_variant.csv'))
print("\nsaved -> outputs/analysis_fp1_iter5b/")
