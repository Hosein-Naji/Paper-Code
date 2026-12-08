#!/usr/bin/env python
"""Iteration-4 Step 0 audits (near-zero compute). (a) TD3 autopsy, (b) PPO audit,
(c) score-degradation from existing best.pt. Reads stored checkpoints/logs; no training."""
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
from src.config import NUM_ASSETS, TD3_PARAMS, PPO_PARAMS, LEVERAGE_MIN, LEVERAGE_MAX
from src.rl.td3 import TD3Agent, TD3Actor
from src.rl.ppo import PPOAgent
from src.rl.agent import GaussianActor

panel = build_master_panel(regime_engine='daily', fp_features=True)
arm, env_cls, act_dim = resolve_arm('full_portfolio')
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
obs_dim = env_cls(panel, 'train', 'none', seed=0).obs_dim
N = NUM_ASSETS
OUT = os.path.join(ROOT, 'outputs/analysis_fp1_iter4'); os.makedirs(OUT, exist_ok=True)


def det_val(agent):
    env = FullPortfolioEnv(panel, 'val', 'none', seed=1)
    obs = env.reset(); done = False
    rets, levs, W, obss = [], [], [], []
    while not done:
        obss.append(obs.copy())
        a = agent.select_action(obs, deterministic=True)
        obs, _, done, info = env.step(a)
        rets.append(info['portfolio_return']); levs.append(info['leverage']); W.append(info['weights'])
    return np.array(rets), np.array(levs), np.array(W), np.array(obss)


def book_tilt_and_vol(W, levs, idx):
    """||w/L - u||_1 per day (u = uniform over available) + realized book vol vs EW vol."""
    av = panel['availability'][idx]
    r = np.expm1(panel['daily_returns'][idx])
    tilts, bret, eret = [], [], []
    for t in range(min(len(W), len(idx))):
        L = levs[t]
        if L < 1e-6:
            continue
        w = W[t] / L
        a = av[t]; nav = max(a.sum(), 1)
        u = a / nav
        tilts.append(np.abs(w - u).sum())
        bret.append(float(np.dot(w, r[t])))       # tilted book, per unit leverage
        eret.append(float((r[t] * a).sum() / nav))  # EW book
    return (float(np.mean(tilts)) if tilts else np.nan,
            float(np.std(bret) * np.sqrt(252)) if bret else np.nan,
            float(np.std(eret) * np.sqrt(252)) if eret else np.nan)


print("\n############ (a) TD3 AUTOPSY ############")
# warm start check + step-0 deterministic exposure (fresh warm-started actor)
torch.manual_seed(0); np.random.seed(0)
fresh = make_agent('td3', obs_dim, act_dim, dev, arm, learning_starts=10**9, total_timesteps=1000)
lev_bias = float(fresh.actor.net[-1].bias[N].item())
sc_bias = float(fresh.actor.net[-1].bias[:N].abs().mean().item())
_, l0, _, _ = det_val(fresh)
print(f"warm start: leverage-head bias={lev_bias:+.3f} (=> L~{LEVERAGE_MIN + 0.5*(LEVERAGE_MAX-LEVERAGE_MIN)*(np.tanh(lev_bias)+1):.2f}), "
      f"score-head |bias| mean={sc_bias:.4f} (0 => uniform). step-0 det val exposure={l0.mean():.3f}")
tl = pd.read_csv(os.path.join(ROOT, 'outputs/smoke_fp1_iter3/td3_default/none_seed1/train_log.csv'))
print("exposure @ steps:", {int(s): round(float(e), 3) for s, e in zip(tl['step'][:3], tl['gross_exposure'][:3])})
# pre-tanh leverage activation from the stored (trained) checkpoint
td = make_agent('td3', obs_dim, act_dim, dev, arm, learning_starts=10**9, total_timesteps=1000)
td.load(os.path.join(ROOT, 'outputs/smoke_fp1_iter3/td3_default/none_seed1/checkpoint.pt'),
        restore_training_state=False)
_, _, _, obss = det_val(td)
with torch.no_grad():
    raw = td.actor(torch.tensor(obss[:250], dtype=torch.float32, device=dev))
z_lev = raw[:, N].cpu().numpy()
z_score = raw[:, :N].cpu().numpy()
sat2 = float((np.abs(z_lev) > 2.0).mean()); sat265 = float((np.abs(z_lev) > 2.65).mean())
dlev_dz = 0.5 * (LEVERAGE_MAX - LEVERAGE_MIN) * (1 - np.tanh(z_lev) ** 2)   # squash slope
eff_noise = TD3_PARAMS['exploration_noise'] * dlev_dz
print(f"trained TD3 leverage head pre-tanh z: mean={z_lev.mean():+.2f} std={z_lev.std():.2f} "
      f"min={z_lev.min():+.2f} max={z_lev.max():+.2f}")
print(f"  tanh-saturation frac |z|>2.0 = {sat2:.2%}, |z|>2.65 (=|tanh|>0.99) = {sat265:.2%}")
print(f"  squash slope dL/dz: mean={dlev_dz.mean():.4f} -> effective leverage exploration noise "
      f"(exp_noise 0.1) mean={eff_noise.mean():.4f}, median={np.median(eff_noise):.4f}")
print(f"  scales: exploration_noise={TD3_PARAMS['exploration_noise']} target_noise={TD3_PARAMS['target_noise']} "
      f"clip={TD3_PARAMS['noise_clip']} (ALL in RAW pre-tanh space)")

print("\n############ (b) PPO AUDIT ############")
print(f"advantage normalization: ON (ppo.py:89, per-rollout (adv-mean)/std)")
print(f"value/return normalization: NONE (value_loss=MSE(value, GAE-returns) raw; REWARD_SCALE=100)")
print(f"entropy_coef={PPO_PARAMS['entropy_coef']}  value_coef={PPO_PARAMS['value_coef']}  lr={PPO_PARAMS['lr']}")
ptl = pd.read_csv(os.path.join(ROOT, 'outputs/smoke_fp1_iter3/ppo_default/none_seed1/train_log.csv'))
print("PPO exposure vs value(critic) loss vs step:")
for _, r in ptl.iterrows():
    print(f"  step {int(r['step']):6d}  exp={r['gross_exposure']:.3f}  value_loss={r['critic_loss']:.4g}  "
          f"reward={r['reward']:+.4f}")
# log-std trajectory from PPO per-interval policy dumps
pd_dir = os.path.join(ROOT, 'outputs/smoke_fp1_iter3/ppo_default/none_seed1')
dumps = sorted(f for f in os.listdir(pd_dir) if f.startswith('policy_'))
print("PPO policy log-std trajectory (score head / leverage head), from per-interval dumps:")
gact = GaussianActor(obs_dim, N)
for f in dumps:
    ck = torch.load(os.path.join(pd_dir, f), map_location='cpu', weights_only=False)
    gact.load_state_dict(ck['actor'])
    with torch.no_grad():
        _, ls = gact.forward(torch.tensor(obss[:200], dtype=torch.float32))
    print(f"  step {ck['step']:6d}: score logstd={ls[:, :N].mean():+.3f} lev logstd={ls[:, N].mean():+.3f} "
          f"| val_exp={ck.get('val_exposure'):.3f} val_logW={ck.get('val_logwealth'):+.3f}")

print("\n############ (c) SCORE DEGRADATION (deterministic val) ############")
vidx = panel['val_idx']; vidx = vidx[vidx >= panel['valid_start_idx']]
r_ = np.expm1(panel['daily_returns'][vidx]); av_ = panel['availability'][vidx]
ew_vol = float((( (r_ * av_).sum(1) / np.clip(av_.sum(1), 1, None) ).std()) * np.sqrt(252))
rows = []
for tag, run_dir, algo, kw in [
    ('iter1 a0.1', 'outputs/sweep_fp1/sac/none_seed1', 'sac', dict(alpha_mode='fixed', fixed_alpha=0.1)),
    ('iter3 cap-1.0 a3e-3', 'outputs/smoke_fp1_iter3/sac_c1.0_a3e-3/none_seed1', 'sac',
     dict(alpha_mode='fixed', fixed_alpha=0.003, log_std_max_score=-1.0, log_std_max_lev=-1.0))]:
    ag = make_agent(algo, obs_dim, act_dim, dev, arm, learning_starts=10**9, total_timesteps=1000, **kw)
    ag.load(os.path.join(ROOT, run_dir, 'best.pt'), restore_training_state=False)
    rets, levs, W, _ = det_val(ag)
    tilt, bvol, evol = book_tilt_and_vol(W, levs, vidx)
    rows.append(dict(run=tag, mean_exposure=round(float(levs.mean()), 3),
                     book_tilt_L1=round(tilt, 3), book_vol_ann=round(bvol, 4),
                     ew_vol_ann=round(evol, 4), book_over_ew_vol=round(bvol / evol, 3)))
cdf = pd.DataFrame(rows)
print(cdf.to_string(index=False))
print(f"(EW val vol reference {ew_vol:.4f}; u = uniform over available names; max possible tilt ~2.0)")
cdf.to_csv(os.path.join(OUT, 'step0c_score_degradation.csv'), index=False)
print("\nsaved -> outputs/analysis_fp1_iter4/")
