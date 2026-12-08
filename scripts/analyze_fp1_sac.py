#!/usr/bin/env python
"""Post-sweep analysis for the FP-1 SAC run (operator request). READ-ONLY: loads best.pt /
checkpoint.pt, runs deterministic val-window passes, and emits CSVs to outputs/analysis_fp1_sac/.
No training. Panel built once."""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json
import torch  # before numpy
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rl.panel import build_master_panel, max_contemporaneous_corr
from src.rl.fp import FullPortfolioEnv
from src.rl.train import make_agent, resolve_arm
from src.config import (SEEDS, ALPHA_MODE, FIXED_ALPHA, FP_SCORE_TEMPERATURE, RF_DAILY,
                        TRANSACTION_COST_RATE, VAL_START, VAL_END, NUM_ASSETS, REGIME_K)

OUT = os.path.join(ROOT, 'outputs', 'analysis_fp1_sac'); os.makedirs(OUT, exist_ok=True)
SWEEP = os.path.join(ROOT, 'outputs', 'sweep_fp1', 'sac')
VARIANTS = ('soft', 'hard', 'none')
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("alpha_mode(config) =", ALPHA_MODE, "fixed_alpha =", FIXED_ALPHA, "tau_s =", FP_SCORE_TEMPERATURE)
panel = build_master_panel(regime_engine='daily', fp_features=True)
arm, env_cls, act_dim = resolve_arm('full_portfolio')
YRS = 252.0


def ann(series_len):
    return series_len / YRS


def sharpe(r):
    r = np.asarray(r, float); s = r.std(ddof=1)
    return 0.0 if len(r) < 2 or s < 1e-9 else float(np.clip(r.mean() / s * np.sqrt(252), -20, 20))


def cagr(r):
    r = np.asarray(r, float); w = float(np.prod(1 + r))
    return w ** (252.0 / len(r)) - 1 if w > 0 else np.nan


def run_ckpt(variant, seed, which):
    path = os.path.join(SWEEP, f'{variant}_seed{seed}', which)
    if not os.path.exists(path):
        return None
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    ag = make_agent('sac', obs_dim, act_dim, DEV, arm, learning_starts=10**9, total_timesteps=1000)
    ag.load(path, restore_training_state=False)
    env = env_cls(panel, 'val', variant, seed=seed)
    obs = env.reset(); done = False
    rets, exps, turns, ftrig = [], [], [], []
    nfz = 0
    while not done:
        a = ag.select_action(obs, deterministic=True)
        obs, _, done, info = env.step(a)
        rets.append(info['portfolio_return']); exps.append(info['gross_exposure'])
        turns.append(info['turnover']); ftrig.append(bool(info.get('freeze_triggered', False)))
        nfz = info.get('n_freezes', 0)
    rets = np.array(rets); turns = np.array(turns)
    return dict(returns=rets, exposure=np.array(exps), turnover=turns,
                sharpe=sharpe(rets), cagr=cagr(rets), mean_exposure=float(np.mean(exps)),
                mean_turnover=float(turns.mean()),
                cost_drag_bps=float((TRANSACTION_COST_RATE * turns).mean() * 252 * 1e4),
                n_freezes=int(nfz), n_freeze_triggers=int(np.sum(ftrig)), n_days=len(rets))


# ---------- items 1, 3, 4, 6: per-seed best.pt + final val tables ----------
rows = []
for v in VARIANTS:
    for sd in SEEDS:
        b = run_ckpt(v, sd, 'best.pt'); f = run_ckpt(v, sd, 'checkpoint.pt')
        m = json.load(open(os.path.join(SWEEP, f'{v}_seed{sd}', 'metric.json')))
        if b is None:
            continue
        rows.append(dict(variant=v, seed=sd,
                         best_val_sharpe=b['sharpe'], best_val_cagr=b['cagr'],
                         best_val_mean_exposure=b['mean_exposure'],
                         best_mean_turnover=b['mean_turnover'], best_cost_drag_bps=b['cost_drag_bps'],
                         best_n_freezes=b['n_freezes'],
                         final_val_sharpe=f['sharpe'], final_val_mean_exposure=f['mean_exposure'],
                         metric_best_sharpe=m['best_sharpe'],
                         metric_val_mean_exposure=m['val_mean_exposure']))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, 'per_seed_val_metrics.csv'), index=False)
print("\n=== per-seed best.pt-on-val (rounded) ===")
print(df.round(4).to_string(index=False))
print("\n=== variant means ===")
print(df.groupby('variant')[['best_val_sharpe', 'best_val_cagr', 'best_val_mean_exposure',
                             'best_mean_turnover', 'best_cost_drag_bps', 'best_n_freezes',
                             'final_val_mean_exposure']].mean().round(4).to_string())

# ---------- item 3: EW-112 + ^OEX on the exact val window ----------
vidx = panel['val_idx']; vidx = vidx[vidx >= panel['valid_start_idx']]
vdates = pd.DatetimeIndex(panel['dates'][vidx])
r = np.expm1(panel['daily_returns'][vidx]); av = panel['availability'][vidx]
ew = (r * av).sum(1) / np.clip(av.sum(1), 1, None)
bench_rows = [dict(benchmark='EW-112', start=str(vdates.min().date()), end=str(vdates.max().date()),
                   n_days=len(ew), sharpe=sharpe(ew), cagr=cagr(ew))]
oex_path = os.path.join(ROOT, 'outputs', 'benchmark_oex.csv')
if os.path.exists(oex_path):
    s = pd.read_csv(oex_path, index_col=0, parse_dates=True).iloc[:, 0]
    oex = s.reindex(vdates).pct_change().dropna().values
    bench_rows.append(dict(benchmark='^OEX', start=str(vdates.min().date()),
                           end=str(vdates.max().date()), n_days=len(oex),
                           sharpe=sharpe(oex), cagr=cagr(oex)))
bdf = pd.DataFrame(bench_rows)
bdf.to_csv(os.path.join(OUT, 'benchmarks_val_window.csv'), index=False)
print("\n=== benchmarks on the exact val window (2018-01-01..2020-12-31) ===")
print(bdf.round(4).to_string(index=False))

# ---------- item 2: leak gates on the FP panel ----------
lin_val = max_contemporaneous_corr(panel, period='val')
lin_test = max_contemporaneous_corr(panel, period='test')
print(f"\n=== leak gates (FP panel) ===\nlinear probe max|corr| val={lin_val:.4f} test={lin_test:.4f}")

# empirical lag confirmation for corr_book63 / avg_corr63
book = np.asarray(panel['book_ret'], float)
ac = np.asarray(panel['avg_corr63'], float)
same = np.corrcoef(ac[vidx], book[vidx])[0, 1]
print(f"avg_corr63 vs same-day book (val): corr={same:.4f} (shift(1)-lagged in panel.py)")

# MLP nonlinear probe on the reconstructed FP 'soft' observation
def fp_soft_obs(idx):
    rows = []
    for i in idx:
        rows.append(np.concatenate([
            panel['mom21'][i], panel['mom63'][i], panel['vol21'][i], panel['vol63'][i],
            panel['availability'][i], np.zeros(NUM_ASSETS), panel['corr_book63'][i],
            panel['block_C'][i], panel['block_D'][i], panel['block_E'][i],
            [panel['avg_corr63'][i], panel['pc1_share63'][i]], panel['dow_onehot'][i],
            panel['fp_soft_forecast'][i], panel['fp_soft_t1'][i], panel['fp_soft_t2'][i],
            [panel['fp_entropy_t1'][i], panel['fp_dp_l1'][i]]]).astype(np.float64))
    return np.vstack(rows)

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
tidx = panel['train_idx']; tidx = tidx[tidx >= panel['valid_start_idx']]
Xtr, Xte = fp_soft_obs(tidx), fp_soft_obs(vidx)
ytr, yte = book[tidx], book[vidx]
sc = StandardScaler().fit(Xtr)
mlp_r2 = []
for seed in (0, 1, 2):
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True,
                       n_iter_no_change=15, max_iter=400, random_state=seed)
    mlp.fit(sc.transform(Xtr), ytr)
    pred = mlp.predict(sc.transform(Xte))
    mlp_r2.append(1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2))
print(f"MLP probe held-out R^2 (val target=book_ret): {[round(x,4) for x in mlp_r2]} (max {max(mlp_r2):.4f})")
json.dump(dict(linear_maxcorr_val=lin_val, linear_maxcorr_test=lin_test,
               avg_corr63_sameday_corr_val=float(same),
               mlp_heldout_r2=[float(x) for x in mlp_r2], mlp_max_r2=float(max(mlp_r2))),
          open(os.path.join(OUT, 'leak_gates.json'), 'w'), indent=2)

# ---------- item 5: exposure/alpha/entropy vs step + val trajectory (2-3 seeds/variant) ----------
traj = []
for v in VARIANTS:
    for sd in (1, 2, 3):
        tl = pd.read_csv(os.path.join(SWEEP, f'{v}_seed{sd}', 'train_log.csv'))
        tl['variant'] = v; tl['seed'] = sd
        traj.append(tl)
        h = np.load(os.path.join(SWEEP, f'{v}_seed{sd}', 'history.npy'), allow_pickle=True).item()
        pd.DataFrame({'val_step': h['val_step'], 'val_sharpe': h['val_sharpe']}).to_csv(
            os.path.join(OUT, f'val_trajectory_{v}_seed{sd}.csv'), index=False)
tr = pd.concat(traj, ignore_index=True)
tr.to_csv(os.path.join(OUT, 'train_trajectories.csv'), index=False)
# decay summary: first step where rolling exposure drops below 0.5 and below warm-start*0.5
dec = []
for (v, sd), g in tr.groupby(['variant', 'seed']):
    g = g.sort_values('step')
    warm = g['gross_exposure'].iloc[0]
    below05 = g.loc[g['gross_exposure'] < 0.5, 'step']
    dec.append(dict(variant=v, seed=sd, warmstart_exposure=round(float(warm), 3),
                    step_exposure_below_0p5=int(below05.iloc[0]) if len(below05) else -1,
                    final_exposure=round(float(g['gross_exposure'].iloc[-1]), 3),
                    alpha_first=round(float(g['alpha'].dropna().iloc[0]), 4) if g['alpha'].notna().any() else None,
                    alpha_last=round(float(g['alpha'].dropna().iloc[-1]), 4) if g['alpha'].notna().any() else None,
                    entropy_last=round(float(g['entropy'].dropna().iloc[-1]), 1) if g['entropy'].notna().any() else None))
decdf = pd.DataFrame(dec)
decdf.to_csv(os.path.join(OUT, 'exposure_decay_summary.csv'), index=False)
print("\n=== exposure decay from warm start (train instrumentation) ===")
print(decdf.to_string(index=False))

# ---------- item 7: checkpoint audit (best.pt vs final) val Sharpe + val log-wealth ----------
aud = []
for v in VARIANTS:
    for sd in (1, 2, 3):
        for which in ('best.pt', 'checkpoint.pt'):
            res = run_ckpt(v, sd, which)
            logw = float(np.sum(np.log(np.clip(1 + res['returns'], 1e-6, None))))
            aud.append(dict(variant=v, seed=sd, checkpoint=which, val_sharpe=round(res['sharpe'], 4),
                            val_logwealth=round(logw, 4), val_final_wealth=round(float(np.prod(1 + res['returns'])), 4),
                            val_mean_exposure=round(res['mean_exposure'], 4)))
auddf = pd.DataFrame(aud)
auddf.to_csv(os.path.join(OUT, 'checkpoint_audit.csv'), index=False)
print("\n=== checkpoint audit (best.pt vs final; val log-wealth = sum log(1+r)) ===")
print(auddf.to_string(index=False))
# also emit the val_sharpe trajectory (all saved intermediate val points from history) note
print("\nNOTE: intermediate policy checkpoints were NOT persisted (only best.pt + final "
      "checkpoint.pt). history.npy holds val_sharpe at each val_interval (see val_trajectory_*.csv); "
      "val log-wealth per intermediate step is unavailable without re-running training with "
      "per-interval checkpoint dumps.")

print("\nAll CSVs ->", OUT)
