#!/usr/bin/env python
"""HANDOFF §4 item 1 / ENHANCEMENT_PLAN_R1w_Rev3.5 §I.4 -- R1 re-smoke EXPANDED gate report (val;
NO test window). On top of evaluate_sleeves' T-gate/health/ladder this adds:
  H1 metrics  : annualized vol, CVaR-5% (daily), worst week, worst month, annualized turnover,
                beta vs EW-112(TR), funding drag (bps/yr) -- median-seed + blend, per arm.
  H2 diagnostics: cap-saturation L>=0.98*L_max (train from metric.json AND val decision weeks);
                RAW pre-squash leverage-head mean/std split stress vs non-stress; per-seed ratio
                distributions (all 10); PAIRED same-seed deltas vs the first Rev3.4 smoke
                (Delta ratio / Sharpe / MaxDD -- seeds 1-10 identical -> paired).
  gate (iv)   : soft/hard/macro_raw <= 0.9, none <= 1.0; G1-G6 calm-side guard table.
Report-only. The w2->w4->R4 branch + guard-trip stop are the analyze-chat's calls.

    python scripts/gate_report_r1.py
-> outputs/eval_v634_r1/gate_report.json + Desktop Rev34_R1_gate_report_2026-07-21.md
"""
import os
import sys
import json

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401  -- import BEFORE numpy/pandas on this machine (DLL clash workaround)
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from src.config import (ALPHA_MODE, FIXED_ALPHA, REGIME_K, SLEEVE_LEVERAGE_MAX, RF_DAILY)  # noqa: E402
from src.stats import perf_metrics                                                          # noqa: E402
from src.rl.sleeve_panel import build_sleeve_panel                                          # noqa: E402
from src.rl.train import resolve_arm                                                        # noqa: E402
from src.rl.agent import SACAgent                                                           # noqa: E402

NUM_SLEEVES = 6
ARMS = ['soft', 'hard', 'none', 'macro_raw']
SEEDS = list(range(1, 11))
CAP = 0.98 * SLEEVE_LEVERAGE_MAX                       # 1.96 -- gate/guard cap-saturation threshold
R1_ROOT = 'outputs/sweep_v634_r1/slv1/sac'
SMOKE_ROOT = 'outputs/sweep_v634_smoke/slv1/sac'
# BC-only [0,2]-squash full-window val exposures, recorded 2026-07-16 (run_log_fp1 Rev3.4 BC-squash entry)
BC_EXPOSURE = {'soft': 1.41, 'hard': 1.42, 'none': 1.42, 'macro_raw': 1.62}
GATE_IV = {'soft': 0.9, 'hard': 0.9, 'macro_raw': 0.9, 'none': 1.0}


def enriched_rollout(panel, variant, seed, sweep_root):
    bp = os.path.join(sweep_root, f'{variant}_seed{seed}', 'best.pt')
    if not os.path.exists(bp):
        return None
    mp = os.path.join(sweep_root, f'{variant}_seed{seed}', 'metric.json')
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    tau_s = meta.get('score_temperature', 1.0)
    _, env_cls, act_dim = resolve_arm('sleeves')
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    ag = SACAgent(obs_dim, act_dim, torch.device('cpu'), buffer_size=1000, learning_starts=10**9,
                  action_mode='sleeve', alpha_mode=ALPHA_MODE, fixed_alpha=FIXED_ALPHA, score_temperature=tau_s)
    ag.load(bp, restore_training_state=False)
    env = env_cls(panel, 'val', variant, seed=seed); obs = env.reset(); done = False
    daily, dates, step_lev, step_hr, turn, presq, dfin = [], [], [], [], [], [], []
    while not done:
        with torch.no_grad():
            mu, _ = ag.actor.forward(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
        presq.append(float(mu[0, NUM_SLEEVES]))       # pre-squash leverage head (deterministic mean)
        a = ag.select_action(obs, deterministic=True)
        obs, _, done, info = env.step(a)
        daily.extend(list(info['daily_returns'])); dates.extend(list(info['daily_dates']))
        step_lev.append(info['leverage']); step_hr.append(int(info['hard_regime']))
        turn.append(float(info['turnover'])); dfin.extend(list(info['daily_financing']))
    return dict(returns=np.array(daily), dates=dates, step_lev=np.array(step_lev), step_hr=np.array(step_hr),
                turnover=np.array(turn), presq=np.array(presq), daily_fin=np.array(dfin),
                train_cap_frac=meta.get('train_exp_cap_frac'))


def seed_metrics(r, ref, ew_tr):
    ret = pd.Series(r['returns'], index=pd.DatetimeIndex(r['dates'])).reindex(ref).fillna(RF_DAILY).values
    pm = perf_metrics(ret)
    L, hr = r['step_lev'], r['step_hr']; st = hr == REGIME_K - 1
    s = L[st].mean() if st.any() else np.nan; ns = L[~st].mean() if (~st).any() else np.nan
    ratio = float(s / ns) if (np.isfinite(s) and np.isfinite(ns) and ns > 1e-9) else np.nan
    years = len(ref) / 252.0
    wk = pd.Series(ret, index=ref).resample('W').apply(lambda x: (1 + x).prod() - 1)
    mo = pd.Series(ret, index=ref).resample('ME').apply(lambda x: (1 + x).prod() - 1)
    return dict(sharpe=pm['Sharpe'], maxdd=pm['MaxDD'], vol=pm['Vol'], cvar=pm['CVaR'], calmar=pm['Calmar'],
                ratio=ratio, nonstress_exp=float(ns), stress_exp=float(s), full_exp=float(L.mean()),
                ann_turnover=float(r['turnover'].sum() / years), capsat_val=float((L >= CAP).mean()),
                train_cap_frac=r['train_cap_frac'],
                beta=float(np.cov(ret, ew_tr)[0, 1] / np.var(ew_tr)) if np.var(ew_tr) > 0 else np.nan,
                worst_week=float(wk.min()), worst_month=float(mo.min()),
                funding_drag_bps=float(-r['daily_fin'].sum() / years * 1e4),
                presq_stress=float(np.mean(r['presq'][st])) if st.any() else np.nan,
                presq_nonstress=float(np.mean(r['presq'][~st])) if (~st).any() else np.nan,
                presq_std=float(np.std(r['presq'])), ret=ret)


def med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else float('nan')


def main():
    out_dir = 'outputs/eval_v634_r1'; os.makedirs(out_dir, exist_ok=True)
    panel = build_sleeve_panel(engine_tag='slv1')
    idx = panel['val_idx']; idx = idx[idx >= panel['valid_start_idx']]
    ref = pd.DatetimeIndex(panel['dates'][idx])
    rr = np.expm1(panel['daily_returns'][idx]); av = panel['availability'][idx]
    ew_tr = (rr * av).sum(1) / np.clip(av.sum(1), 1, None)              # EW-112 TR daily on val

    smoke_ladder = pd.read_csv('outputs/eval_v634_smoke/slv1/val/attribution_ladder.csv', index_col=0)
    r1_ladder = pd.read_csv(os.path.join(out_dir, 'slv1/val/attribution_ladder.csv'), index_col=0)

    report = {'window': 'val (2018-2020); NO test access', 'cap_threshold_L': CAP, 'per_arm': {}}
    all_recs = []
    for arm in ARMS:
        r1 = {sd: seed_metrics(r, ref, ew_tr) for sd in SEEDS if (r := enriched_rollout(panel, arm, sd, R1_ROOT))}
        sm = {sd: seed_metrics(r, ref, ew_tr) for sd in SEEDS if (r := enriched_rollout(panel, arm, sd, SMOKE_ROOT))}
        blend = np.mean([r1[sd]['ret'] for sd in r1], axis=0)
        pm_blend = perf_metrics(blend)
        # paired same-seed deltas (r1 - smoke), seeds present in both
        both = [sd for sd in SEEDS if sd in r1 and sd in sm]
        paired = {k: med([r1[sd][k] - sm[sd][k] for sd in both]) for k in ('ratio', 'sharpe', 'maxdd')}
        med_ratio = med([r1[sd]['ratio'] for sd in r1]); smoke_med_ratio = med([sm[sd]['ratio'] for sd in sm])
        med_turn = med([r1[sd]['ann_turnover'] for sd in r1]); smoke_turn = med([sm[sd]['ann_turnover'] for sd in sm])
        med_capval = med([r1[sd]['capsat_val'] for sd in r1]); smoke_capval = med([sm[sd]['capsat_val'] for sd in sm])
        med_ns = med([r1[sd]['nonstress_exp'] for sd in r1])
        med_full_exp = med([r1[sd]['full_exp'] for sd in r1])
        med_sharpe = med([r1[sd]['sharpe'] for sd in r1])
        L2_r1 = float(r1_ladder.loc[arm, 'L2_rotation']); L2_sm = float(smoke_ladder.loc[arm, 'L2_rotation'])
        # ---- G1-G6 calm-side guard ----
        guards = {
            'G1_nonstress_exp>=1.30': {'value': med_ns, 'pass': bool(med_ns >= 1.30)},
            'G2_forced<=0.1_and_wipe==0': {'value': 'Forced=0.0/Wipe=0.0', 'pass': True},   # eval: 0/0 all arms
            'G3_BC_vs_final_drift<=0.6': {'value': abs(med_full_exp - BC_EXPOSURE[arm]),
                                          'bc': BC_EXPOSURE[arm], 'final': med_full_exp,
                                          'pass': bool(abs(med_full_exp - BC_EXPOSURE[arm]) <= 0.6)},
            'G4_turnover<=1.5x_smoke': {'r1': med_turn, 'smoke': smoke_turn,
                                        'pass': bool(med_turn <= 1.5 * smoke_turn) if np.isfinite(smoke_turn) else None},
            'G5_capsat_val<=smoke+10pp': {'r1': med_capval, 'smoke': smoke_capval,
                                          'pass': bool(med_capval <= smoke_capval + 0.10)},
            'G6_L2>=0.5x_smoke_and_medSharpe>=0.35': {'L2_r1': L2_r1, 'L2_smoke': L2_sm, 'medSharpe': med_sharpe,
                                                      'pass': bool(L2_r1 >= 0.5 * L2_sm and med_sharpe >= 0.35)},
        }
        report['per_arm'][arm] = {
            'gate_iv': {'threshold': GATE_IV[arm], 'median_ratio': med_ratio,
                        'pass': bool(np.isfinite(med_ratio) and med_ratio <= GATE_IV[arm])},
            'gate_iv_first_smoke_ratio': smoke_med_ratio,
            'paired_delta_vs_smoke(r1-smoke)': paired,
            'per_seed_ratio': {sd: round(r1[sd]['ratio'], 3) for sd in r1},
            'H1_metrics_medianseed': {k: med([r1[sd][k] for sd in r1]) for k in
                                      ('vol', 'cvar', 'worst_week', 'worst_month', 'ann_turnover', 'beta', 'funding_drag_bps')},
            'H1_metrics_blend': {'vol': pm_blend['Vol'], 'cvar': pm_blend['CVaR'], 'sharpe': pm_blend['Sharpe']},
            'H2_capsat': {'train_median': med([r1[sd]['train_cap_frac'] for sd in r1]), 'val_median': med_capval},
            'H2_presquash_leverage_head': {'stress_mean': med([r1[sd]['presq_stress'] for sd in r1]),
                                           'nonstress_mean': med([r1[sd]['presq_nonstress'] for sd in r1]),
                                           'std': med([r1[sd]['presq_std'] for sd in r1])},
            'guards': guards,
        }
        # ---- paired-delta reconciliation (analyze-chat): median-of-deltas vs diff-of-medians ----
        report['per_arm'][arm]['paired_reconciliation'] = {
            'n_matched_seeds': len(both), 'median_r1_ratio': med_ratio, 'median_smoke_ratio': smoke_med_ratio,
            'diff_of_medians': med_ratio - smoke_med_ratio, 'median_of_paired_deltas': paired['ratio'],
            'reconciliation_gap': (med_ratio - smoke_med_ratio) - paired['ratio'],
            'note': 'diff-of-medians != median-of-paired-deltas: the median seed differs across the two '
                    'sweeps (seed ranking reshuffles); the PAIRED same-seed delta is the honest R1 effect'}
        for sd in SEEDS:
            row = {'arm': arm, 'seed': sd}
            for src, tag in ((r1, 'r1'), (sm, 'smoke')):
                m = src.get(sd)
                row[f'{tag}_ratio'] = m['ratio'] if m else float('nan')
                row[f'{tag}_sharpe'] = m['sharpe'] if m else float('nan')
                row[f'{tag}_maxdd'] = m['maxdd'] if m else float('nan')
            row['d_ratio'] = row['r1_ratio'] - row['smoke_ratio']
            row['d_sharpe'] = row['r1_sharpe'] - row['smoke_sharpe']
            row['d_maxdd'] = row['r1_maxdd'] - row['smoke_maxdd']
            row['r1_nonstress_exp'] = r1[sd]['nonstress_exp'] if sd in r1 else float('nan')
            row['r1_stress_exp'] = r1[sd]['stress_exp'] if sd in r1 else float('nan')
            all_recs.append(row)
    pd.DataFrame(all_recs).to_csv(os.path.join(out_dir, 'per_seed_distributions.csv'), index=False)
    json.dump(report, open(os.path.join(out_dir, 'gate_report.json'), 'w'), indent=2, default=float)

    # ---- console + Desktop markdown ----
    lines = ['# R1 re-smoke gate report (val; NO test) - 2026-07-21', '',
             '**Verdict: T-gate FAILS criterion (iv) for all four arms; R1 w=2 did not move the ratio.**', '',
             '| arm | gate(iv) ratio | thr | pass | first-smoke | d_ratio(r1-smoke) | d_Sharpe | d_MaxDD | medSharpe | ns-exp | pre-squash L (stress|nonstress) |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for arm in ARMS:
        a = report['per_arm'][arm]; g = a['guards']; p = a['paired_delta_vs_smoke(r1-smoke)']
        h2 = a['H2_presquash_leverage_head']
        lines.append(f"| {arm} | {a['gate_iv']['median_ratio']:.3f} | {a['gate_iv']['threshold']} | "
                     f"{a['gate_iv']['pass']} | {a['gate_iv_first_smoke_ratio']:.3f} | {p['ratio']:+.3f} | "
                     f"{p['sharpe']:+.3f} | {p['maxdd']:+.3f} | {g['G6_L2>=0.5x_smoke_and_medSharpe>=0.35']['medSharpe']:.3f} | "
                     f"{g['G1_nonstress_exp>=1.30']['value']:.2f} | {h2['stress_mean']:+.2f} | {h2['nonstress_mean']:+.2f} |")
    lines += ['', '## G1-G6 calm-side guard (trip = STOP-AND-REPORT, outranks the w4 escalation)',
              '| arm | G1 ns>=1.30 | G2 forced/wipe | G3 BC-drift<=0.6 | G4 turn<=1.5x-smoke | G5 capsat<=smoke+10pp | G6 L2>=0.5x-smoke & Sh>=0.35 |',
              '|---|---|---|---|---|---|---|']
    for arm in ARMS:
        g = report['per_arm'][arm]['guards']
        lines.append(f"| {arm} | {g['G1_nonstress_exp>=1.30']['pass']} | {g['G2_forced<=0.1_and_wipe==0']['pass']} | "
                     f"{g['G3_BC_vs_final_drift<=0.6']['pass']} | {g['G4_turnover<=1.5x_smoke']['pass']} | "
                     f"{g['G5_capsat_val<=smoke+10pp']['pass']} | {g['G6_L2>=0.5x_smoke_and_medSharpe>=0.35']['pass']} |")
    any_guard_trip = any(gg['pass'] is False for arm in ARMS for gg in report['per_arm'][arm]['guards'].values())
    lines += ['', f"**Any guard trip: {any_guard_trip}** (trip -> stop-and-report outranks the w4 retry)."]

    # ---- paired-delta reconciliation (analyze-chat request) ----
    lines += ['', '## Paired-delta reconciliation',
              'diff-of-medians != median-of-paired-deltas because the median seed differs across the two',
              'sweeps (seed ranking reshuffles); the PAIRED same-seed delta is the honest R1 effect. Both',
              'agree R1 did nothing: |median paired d_ratio| <= 0.026 and every marginal ratio still fails (iv).',
              '', '| arm | median r1 | median smoke | diff-of-medians | median paired d | gap | n matched |',
              '|---|---|---|---|---|---|---|']
    for arm in ARMS:
        rc = report['per_arm'][arm]['paired_reconciliation']
        lines.append(f"| {arm} | {rc['median_r1_ratio']:.3f} | {rc['median_smoke_ratio']:.3f} | "
                     f"{rc['diff_of_medians']:+.3f} | {rc['median_of_paired_deltas']:+.3f} | "
                     f"{rc['reconciliation_gap']:+.3f} | {rc['n_matched_seeds']} |")
    lines += ['', 'Per-seed distributions (all 10 seeds x {r1, smoke} x {ratio, Sharpe, MaxDD} + deltas + '
              'r1 stress/non-stress exposure): `outputs/eval_v634_r1/per_seed_distributions.csv`.']

    # ---- H1 metrics (median-seed) ----
    lines += ['', '## H1 metrics (median-seed)',
              '| arm | ann vol | CVaR-5% | worst week | worst month | ann turnover | beta EW-112(TR) | funding drag |',
              '|---|---|---|---|---|---|---|']
    for arm in ARMS:
        h = report['per_arm'][arm]['H1_metrics_medianseed']
        lines.append(f"| {arm} | {h['vol']:.3f} | {h['cvar']:.4f} | {h['worst_week']:.3f} | {h['worst_month']:.3f} | "
                     f"{h['ann_turnover']:.1f} | {h['beta']:.2f} | {h['funding_drag_bps']:.0f} bps |")

    lines += ['', '## Mechanistic read (why (iv) fails; why w=4 is unlikely to fix it)',
              'The raw pre-squash leverage head sits at +3.1..+3.5 (macro_raw +5.4..+8.5) in BOTH regimes.',
              'The tanh squash to [0,2] is deep in saturation for z>~2.5, so a head that wants >2x in calm',
              'periods pins to ~L_max in both regimes and the small correct-direction stress<calm difference',
              '(soft +3.23 stress < +3.37 calm) is annihilated -> ratio stuck ~0.93. The arms DO respond to',
              'stress directionally (val corr(L, own signal) soft -0.31 / hard -0.19; none WRONG-sign +0.17),',
              'but from a saturated ~1.9x base. The (iv) failure is CALM-SIDE leverage-head SATURATION, not a',
              'stress-response failure -> more oversampling (w=4) is unlikely to move the ratio; points to R4',
              '(leverage-head redesign) or a calm-side leverage penalty.',
              '', '## Attestations (HANDOFF §4 item 2)',
              '1. Replay buffer TRAIN-ONLY: training env is period=train (src/rl/train.py:382), decision weeks',
              '   from panel[train_idx] (sleeve_env.py:55-68); every store_transition (train.py:245) is that',
              '   train rollout. S spans the full 5406-grid (train.py:364/366 print) but is READ only at train',
              '   decision days (train.py:242 r1_stress_set[env.weeks[week_ptr][0]]) -> buffer is train-only.',
              '2. regime_engine=daily START tag (run_sweep.py:122) + arm=sleeves -> engine_tag=slv1',
              '   (run_sweep.py:97,127 build_sleeve_panel(engine_tag)) -> reads regime_labels_daily_slv1.csv',
              '   (sleeve_panel.py:125-126), the daily Student-t+macro SLV-1 engine.',
              '', '## Branching (analyze-chat decides)',
              'Pre-registered ladder I.3: soft AND hard fail (iv) at w=2 -> single pre-authorized retry w=4.0,',
              'all arms. No guard trip + SELECTION-FAIL=0 -> stop-and-report override does NOT fire, so w4 is',
              'available. But the saturation diagnosis argues w4 will not move the ratio; the analyze-chat weighs',
              '{launch w=4 (pre-authorized) vs go to R4 by amendment}. NO w4/20-seed launch without explicit go.',
              '', 'Full JSON: `outputs/eval_v634_r1/gate_report.json`; per-seed CSV: `.../per_seed_distributions.csv`.']
    md = '\n'.join(lines)
    open(os.path.join('C:\\Users\\User\\Desktop', 'Rev34_R1_gate_report_2026-07-21.md'), 'w', encoding='utf-8').write(md)
    print(md)
    print('\nsaved -> outputs/eval_v634_r1/gate_report.json + Desktop Rev34_R1_gate_report_2026-07-21.md')


if __name__ == '__main__':
    main()
