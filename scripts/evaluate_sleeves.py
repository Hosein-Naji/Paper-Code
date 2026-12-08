#!/usr/bin/env python
"""DESIGN_V6_SLV1 §10.3 (§13.10) -- sleeve-arm evaluation suite. VAL by default (train/val only);
--period test is the single gated §10 look (operator, after freeze). E1 (co-primary tail + TR
benchmarks + rules + IQM), E2/E3 (HAC + block-bootstrap Sharpe diffs incl. macro-raw + placebo rows),
E4/E4b (continuous transition regressions), theta (p75/p90 of ||dp||_1 on train+val), transition-vs-
calm table, E6 (Brier vs persistence + DM), E7 (PSR/DSR, cumulative n_trials).

  python scripts/evaluate_sleeves.py --engine slv1 --period val --sweep-root outputs/sweep_v6/slv1/sac
Outputs -> outputs/eval_v6/<engine>/<period>/. VAL never touches the n_trials counter."""
import os, sys, json, argparse
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401  -- import BEFORE numpy/pandas on this machine (DLL clash workaround)
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.config import (ALPHA_MODE, FIXED_ALPHA, TRAIN_START, TRAIN_END, VAL_START, VAL_END, REGIME_K,
                        THETA_P75, THETA_P90, THETA_NOTE, RF_DAILY, SLEEVE_LEVERAGE_MAX)
from src.stats import (perf_metrics, sharpe_diff_test, stationary_bootstrap_ci, hac_regression,
                       brier_multiclass, diebold_mariano, probabilistic_sharpe_ratio,
                       deflated_sharpe_ratio)
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_rules import sleeve_rules_extended, run_sleeve_rule
from src.baselines import vol_target_leverage, regime_voltarget_hard, regime_voltarget_soft
from src.rl.train import resolve_arm
from src.rl.agent import SACAgent

METRICS = ['CAGR', 'Vol', 'Sharpe', 'Sortino', 'MaxDD', 'CVaR', 'Calmar', 'DDduration']

# Rev 3.6 pre-registered seed count. METHODOLOGY §4.4 ("20 seeds, no escalation, including both placebo
# arms") and PREREG §0/§5 (`placebo_seed_count = 20`, matched to the main arms -- an unmatched count makes
# half the paired contrasts impossible). NOT read from config/config.yaml, whose `sweep.seeds` is the
# SUPERSEDED 10-seed escalation ladder and which is frozen inside the data manifest (md5 8ca55afd) so it
# cannot be corrected without a re-freeze. NOT yet in eval_frozen_constants_rev36a.json because that
# artifact is CLOSED until WO-8 -- migrate it there at WO-8 (register item).
REV36_SEED_COUNT = 20


def eval_ckpt(panel, variant, seed, sweep_root, period):
    bp = os.path.join(sweep_root, f'{variant}_seed{seed}', 'best.pt')
    if not os.path.exists(bp):
        return None
    mp = os.path.join(sweep_root, f'{variant}_seed{seed}', 'metric.json')
    tau_s = json.load(open(mp)).get('score_temperature', 1.0) if os.path.exists(mp) else 1.0
    _, env_cls, act_dim = resolve_arm('sleeves')
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    dev = torch.device('cpu')
    agent = SACAgent(obs_dim, act_dim, dev, buffer_size=1000, learning_starts=10**9,
                     action_mode='sleeve', alpha_mode=ALPHA_MODE, fixed_alpha=FIXED_ALPHA,
                     score_temperature=tau_s)
    agent.load(bp, restore_training_state=False)
    env = env_cls(panel, period, variant, seed=seed)
    obs = env.reset(); done = False
    daily, ddts, exp = [], [], []; nf = 0; nfd = 0
    step_lev = []; step_hr = []; step_dp = []
    dlev, drisky, dtc, dfin, dforced = [], [], [], [], []   # Rev 3.4 §3.5 daily attribution components
    sig = {'sigma_mix': [], 'p_stress': [], 'sigma_argmax': [], 'book_vol21': [], 'vix': []}
    while not done:
        di = env.weeks[env.week_ptr][0]   # decision day BEFORE the step (Task 5b: L-responsiveness signals)
        a = agent.select_action(obs, deterministic=True, b_t=env.current_bt)   # Rev 3.6 R4-B: frozen baseline
        obs, _, done, info = env.step(a)
        daily.extend(list(info['daily_returns'])); ddts.extend(list(info['daily_dates']))
        exp.append(info['leverage']); nf = info['n_freezes']; nfd = info['n_forced_delev']
        step_lev.append(info['leverage']); step_hr.append(int(info['hard_regime'])); step_dp.append(float(info['dp_l1']))
        dlev.extend(list(info['daily_leverage'])); drisky.extend(list(info['daily_risky_pnl']))
        dtc.extend(list(info['daily_tc'])); dfin.extend(list(info['daily_financing'])); dforced.extend(list(info['daily_forced']))
        sig['sigma_mix'].append(float(panel['slv1_sigma_mix'][di]))
        sig['p_stress'].append(float(panel['slv1_soft_t1'][di][REGIME_K - 1]))
        sig['sigma_argmax'].append(float(panel['slv1_sigma_argmax'][di]))
        sig['book_vol21'].append(float(panel['book_vol21'][di]))
        sig['vix'].append(float(panel['macro_raw'][di][0]))
    return dict(returns=np.array(daily), dates=ddts, mean_exposure=float(np.mean(exp)),
                n_freezes=int(nf), n_forced_delev=int(nfd), wiped_out=bool(nf > 0), ruined=False,
                step_lev=np.array(step_lev), step_hr=np.array(step_hr), step_dp=np.array(step_dp),
                daily_lev=np.array(dlev), daily_risky=np.array(drisky), daily_tc=np.array(dtc),
                daily_fin=np.array(dfin), daily_forced=np.array(dforced), signals=sig)


def iqm(x):
    x = np.sort(np.asarray(x, float)); n = len(x); k = n // 4
    return float(x[k:n - k].mean()) if n - 2 * k > 0 else float(x.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', default='slv1'); ap.add_argument('--period', default='val')
    ap.add_argument('--sweep-root', default=None)
    ap.add_argument('--variants', nargs='+', default=['soft', 'hard', 'none', 'macro_raw'])
    ap.add_argument('--placebo-root', default=None, help='root with placebo-soft/hard sweeps')
    ap.add_argument('--seeds', nargs='+', type=int, default=list(range(1, REV36_SEED_COUNT + 1)))
    ap.add_argument('--allow-seed-count', action='store_true',
                    help=f'permit a seed count other than the pre-registered {REV36_SEED_COUNT} '
                         f'(default HARD-FAIL). ONLY for re-evaluating archived pre-Rev-3.6 sweeps; '
                         f'the confirmatory evaluation must NEVER pass this flag.')
    ap.add_argument('--out-root', default='outputs/eval_v634', help='Rev 3.4 output root (was eval_v6; kept separate)')
    args = ap.parse_args()
    assert args.period in ('val', 'test'), 'sleeve eval: val (default) or the gated test look'
    # --- fail-closed seed-count gate (1 of 2): the REQUESTED count ---
    if len(args.seeds) != REV36_SEED_COUNT and not args.allow_seed_count:
        raise SystemExit(
            f"[SEED-COUNT FAIL-CLOSED] requested {len(args.seeds)} seeds "
            f"({min(args.seeds)}..{max(args.seeds)}) but the pre-registered count is {REV36_SEED_COUNT} "
            f"(METHODOLOGY Rev3.6 §4.4; PREREG §0/§5). Aborting rather than silently reporting a "
            f"confirmatory result at reduced N. Pass --allow-seed-count ONLY for an archived "
            f"pre-Rev-3.6 sweep.")
    sweep_root = args.sweep_root or os.path.join('outputs', 'sweep_v6', args.engine, 'sac')
    out_dir = os.path.join(args.out_root, args.engine, args.period); os.makedirs(out_dir, exist_ok=True)
    panel = build_sleeve_panel(engine_tag=args.engine)

    # theta = p75 (primary) / p90 (secondary) of ||dp||_1 on TRAIN+VAL under the SLV-1 engine.
    # Task 4: use the config-FROZEN theta if recorded (§10 freeze), else compute; transition = ||dp||>p75.
    tv = np.r_[panel['train_idx'], panel['val_idx']]; tv = tv[tv >= panel['valid_start_idx']]
    dp_all = np.asarray(panel['slv1_dp_l1'], float)
    theta = {'p75': float(THETA_P75) if THETA_P75 is not None else float(np.quantile(dp_all[tv], 0.75)),
             'p90': float(THETA_P90) if THETA_P90 is not None else float(np.quantile(dp_all[tv], 0.90)),
             'source': 'config-frozen' if THETA_P75 is not None else 'computed', 'note': THETA_NOTE}

    # --- per-arm seed-averaged daily path on the period ---
    per_seed, paths, exposures, freezes, ruin_freq = {}, {}, {}, {}, {}
    forced_delev_frac, forced_delev_rate, wipeout_frac, exp_fullwindow, exp_traded = {}, {}, {}, {}, {}
    raw = {}
    # fail-closed seed-count gate (2 of 2): the DELIVERED count per arm. eval_ckpt returns None for a
    # missing best.pt and the comprehension silently drops it, so a partially-complete sweep would
    # otherwise report a confirmatory result at reduced -- and ARM-DEPENDENT -- N. Differential N across
    # arms is worse than uniformly-reduced N: it confounds the paired contrasts directly (PREREG §4.1).
    missing = {}
    for v in args.variants:
        got = {sd: r for sd in args.seeds if (r := eval_ckpt(panel, v, sd, sweep_root, args.period))}
        gone = [sd for sd in args.seeds if sd not in got]
        if gone:
            missing[v] = gone
        if got:
            raw[v] = list(got.values())
    if missing and not args.allow_seed_count:
        raise SystemExit(
            "[SEED-COUNT FAIL-CLOSED] missing best.pt for: "
            + "; ".join(f"{v} seeds {m}" for v, m in missing.items())
            + f"\nRequested {len(args.seeds)} seeds per arm under {sweep_root}. Delivered counts: "
            + ", ".join(f"{v}={len(raw.get(v, []))}" for v in args.variants)
            + ".\nAborting: a partially-complete sweep yields arm-dependent N, which confounds the "
              "paired contrasts. Finish the sweep, or pass --allow-seed-count for an archived run.")
    if not raw:
        raise SystemExit(f'no sleeve checkpoints under {sweep_root}')
    # ref = FULL period trading days. Rev 3.4: episodes run the full period (no terminal ruin), so
    # there is nothing to truncate; any genuinely-missing day fills with rf (§3.2 post-wipeout capital
    # earns rf to window end -- applies to freeze-to-end paths).
    idx_full = panel[f'{args.period}_idx']; idx_full = idx_full[idx_full >= panel['valid_start_idx']]
    ref = pd.DatetimeIndex(panel['dates'][idx_full])
    _years = len(ref) / 252.0

    def align(returns, dates):
        return pd.Series(np.asarray(returns, float), index=pd.DatetimeIndex(dates)).reindex(ref).fillna(RF_DAILY).values

    for v, runs in raw.items():
        rmat = np.vstack([align(r['returns'], r['dates']) for r in runs])
        per_seed[v] = rmat; paths[v] = rmat.mean(0)
        exposures[v] = float(np.mean([r['mean_exposure'] for r in runs]))   # traded-life mean (continuity)
        freezes[v] = float(np.mean([r['n_freezes'] for r in runs]))
        ruin_freq[v] = 0.0   # Rev 3.4: no terminal ruin; use forced_delev/wipeout stats below
        # Rev 3.4 §3.4 forced-deleverage / wipeout statistics
        forced_delev_frac[v] = float(np.mean([r['n_forced_delev'] > 0 for r in runs]))
        forced_delev_rate[v] = float(np.mean([r['n_forced_delev'] / _years for r in runs]))
        wipeout_frac[v] = float(np.mean([r['wiped_out'] for r in runs]))
        # Rev 3.4 §3.3 exposure: full-window (all days, frozen=0) + traded-life (deployed days), median-seed
        _fw = [float(r['daily_lev'].mean()) for r in runs]
        _tl = [float(r['daily_lev'][r['daily_lev'] > 1e-9].mean()) if (r['daily_lev'] > 1e-9).any() else 0.0 for r in runs]
        exp_fullwindow[v] = float(np.median(_fw)); exp_traded[v] = float(np.median(_tl))

    # Task 5(b): L-responsiveness -- corr of deterministic L_t with the arm's OWN signal on val
    SIGKEY = {'soft': 'sigma_mix', 'hard': 'sigma_argmax', 'none': 'book_vol21', 'macro_raw': 'vix'}
    def _corr(runs, key):
        cs = [float(np.corrcoef(r['step_lev'], np.array(r['signals'][key]))[0, 1])
              for r in runs if r['step_lev'].std() > 1e-9 and np.array(r['signals'][key]).std() > 1e-9]
        return float(np.mean(cs)) if cs else float('nan')
    l_resp = {}
    for v, runs in raw.items():
        d = {f'corr_L_{SIGKEY[v]}': _corr(runs, SIGKEY[v])}
        if v == 'soft':
            d['corr_L_p_stress'] = _corr(runs, 'p_stress')
        l_resp[v] = d

    # T3: stress-conditional exposure per arm (mean det. val gross exposure on stress vs non-stress
    # vs transition days). The pathology is UNCONDITIONAL saturation -- stress exposure NOT < non-stress.
    stress_exp = {}
    for v, runs in raw.items():
        s, n, t = [], [], []
        for r in runs:
            L, hr, dp = r['step_lev'], r['step_hr'], r['step_dp']
            s.append(L[hr == REGIME_K - 1].mean() if (hr == REGIME_K - 1).any() else np.nan)
            n.append(L[hr != REGIME_K - 1].mean() if (hr != REGIME_K - 1).any() else np.nan)
            t.append(L[dp > 0].mean() if (dp > 0).any() else np.nan)
        stress_exp[v] = dict(stress=float(np.nanmean(s)), nonstress=float(np.nanmean(n)),
                             transition=float(np.nanmean(t)))

    # --- benchmarks (TR) + rules through the env ---
    idx = panel[f'{args.period}_idx']; idx = idx[idx >= panel['valid_start_idx']]
    r = np.expm1(panel['daily_returns'][idx]); av = panel['availability'][idx]
    ew = pd.Series((r * av).sum(1) / np.clip(av.sum(1), 1, None),
                   index=pd.DatetimeIndex(panel['dates'][idx])).reindex(ref).fillna(0.0).values
    oex = pd.read_csv('outputs/benchmark_oex_tr.csv', index_col=0, parse_dates=True).iloc[:, 0].reindex(ref).pct_change().fillna(0.0).values
    bench = {'EW-112(TR)': ew, '^OEX(TR)': oex}
    rule_paths, rcal = sleeve_rules_extended(panel, args.period)
    rules_aligned = {n: align(p['returns'], p['dates']) for n, p in rule_paths.items()}

    # --- E1 (blend aggregation; Rev 3.4 §3.4 forced-delev/wipeout replace RuinFreq) ---
    rows = {}
    for v, p in paths.items():
        m = {k: perf_metrics(p)[k] for k in METRICS}
        m['MeanExposure'] = exposures[v]; m['MeanExp_fullwindow'] = exp_fullwindow[v]
        m['Freezes'] = freezes[v]; m['ForcedDelevFrac'] = forced_delev_frac[v]
        m['ForcedDelevRate'] = forced_delev_rate[v]; m['WipeoutFrac'] = wipeout_frac[v]
        m['Sharpe_seed_std'] = float(np.std([perf_metrics(per_seed[v][i])['Sharpe'] for i in range(len(per_seed[v]))]))
        rows[v] = m
    for bn, br in bench.items():
        rows[bn] = {k: perf_metrics(br)[k] for k in METRICS}
    for rn, rp in rules_aligned.items():
        m = {k: perf_metrics(rp)[k] for k in METRICS}; m['MeanExposure'] = float(np.mean(rule_paths[rn]['leverage']))
        rows[rn] = m
    # Decision 1: DISCLOSED daily-cadence rule rows (context only; primary cadence is weekly, §5.3 kept)
    _daily = {'VolTarget': lambda p, i: vol_target_leverage(float(p['book_vol21'][i]), rcal['sigma_star']),
              'HardRegimeVolTarget': lambda p, i: regime_voltarget_hard(int(p['slv1_hard_fc'][i]), rcal['vol_table'], rcal['sigma_star']),
              'SoftRegimeVolTarget': lambda p, i: regime_voltarget_soft(p['slv1_soft_fc'][i], rcal['vol_table'], rcal['sigma_star'])}
    for rn, fn in _daily.items():
        dp = run_sleeve_rule(panel, fn, args.period, decision_freq='daily')
        rr = align(dp['returns'], dp['dates'])
        m = {k: perf_metrics(rr)[k] for k in METRICS}; m['MeanExposure'] = float(np.mean(dp['leverage']))
        rows[f'{rn}|cadence=daily'] = m
    E1 = pd.DataFrame(rows).T; E1.to_csv(os.path.join(out_dir, 'E1_performance_table.csv'))

    # IQM Sharpe per arm
    iqm_sharpe = {}
    rng = np.random.default_rng(0)
    for v in per_seed:
        sh = np.array([perf_metrics(per_seed[v][i])['Sharpe'] for i in range(len(per_seed[v]))])
        boot = [iqm(rng.choice(sh, len(sh), replace=True)) for _ in range(2000)]
        iqm_sharpe[v] = dict(iqm=iqm(sh), ci_lo=float(np.percentile(boot, 2.5)),
                             ci_hi=float(np.percentile(boot, 97.5)), n_seeds=len(sh))

    # --- E2/E3: HAC Sharpe diffs + block-bootstrap CI ---
    def contrast(a, b):
        h = sharpe_diff_test(a, b)
        ci = stationary_bootstrap_ci(np.column_stack([a, b]),
                                     lambda x: x[:, 0].mean() / (x[:, 0].std() + 1e-12) - x[:, 1].mean() / (x[:, 1].std() + 1e-12),
                                     mean_block=20, B=2000)
        return dict(delta_ann=(h['sr_a'] - h['sr_b']) * np.sqrt(252), tstat=h['tstat'], pvalue=h['pvalue'],
                    boot_ci=[ci['lo'] * np.sqrt(252), ci['hi'] * np.sqrt(252)])
    E2 = {}
    pw = [('soft', 'hard'), ('soft', 'none'), ('hard', 'none'),
          ('soft', 'macro_raw'), ('hard', 'macro_raw'), ('macro_raw', 'none')]
    for a, b in pw:
        if a in paths and b in paths:
            E2[f'{a}-{b}'] = contrast(paths[a], paths[b])
    for v in paths:
        E2[f'{v}-EW112TR'] = contrast(paths[v], bench['EW-112(TR)'])
    match = {'soft': 'SoftRegimeVolTarget', 'hard': 'HardRegimeVolTarget', 'none': 'VolTarget', 'macro_raw': 'VolTarget'}
    for v in paths:
        if match[v] in rules_aligned:
            E2[f'{v}-{match[v]}'] = contrast(paths[v], rules_aligned[match[v]])
    if 'SoftRegimeVolTarget' in rules_aligned and 'HardRegimeVolTarget' in rules_aligned:
        E2['SoftRVT-HardRVT'] = contrast(rules_aligned['SoftRegimeVolTarget'], rules_aligned['HardRegimeVolTarget'])

    # --- placebo decomposition (soft-placebo_soft, hard-placebo_hard) if present ---
    placebo = {}
    if args.placebo_root:
        for v in ('soft', 'hard'):
            proot = os.path.join(args.placebo_root.replace('PLC', v))
            pnl = build_sleeve_panel(engine_tag=args.engine, placebo=v)
            pr = [rr for sd in args.seeds if (rr := eval_ckpt(pnl, v, sd, proot, args.period))]
            if pr and v in paths:
                pm = np.vstack([align(x['returns'], x['dates']) for x in pr]).mean(0)
                placebo[f'{v}-placebo_{v}'] = contrast(paths[v], pm)

    # --- E4/E4b: continuous transition regressions (aligned to val daily) ---
    dmap = pd.Series(np.arange(len(panel['dates'])), index=pd.DatetimeIndex(panel['dates']))
    ii = dmap.reindex(ref).dropna().astype(int).values
    E4 = {'theta': theta, 'regressors': ['const', 'dp_l1', 'book_vol21']}
    if 'soft' in paths and len(ii) == len(ref):
        X = np.column_stack([dp_all[ii], np.asarray(panel['book_vol21'], float)[ii]])
        for other in ('hard', 'none'):
            if other in paths:
                E4[f'soft-{other}'] = hac_regression(paths['soft'] - paths[other], X)
                E4[f'soft-{other}_downside'] = hac_regression(np.minimum(paths['soft'] - paths[other], 0.0), X)

    # --- transition-vs-calm conditional table (theta p75) ---
    cond = {}
    if len(ii) == len(ref):
        trans = dp_all[ii] > theta['p75']
        for v in paths:
            for lab, msk in (('transition', trans), ('calm', ~trans)):
                if msk.sum() > 5:
                    cond[f'{v}_{lab}'] = {**{k: perf_metrics(paths[v][msk])[k] for k in METRICS}, 'n': int(msk.sum())}
    pd.DataFrame(cond).T.to_csv(os.path.join(out_dir, 'transition_conditional_table.csv'))

    # --- E6 calibration on the period (Brier vs persistence + DM) ---
    canon = pd.read_csv(f'outputs/regime_primary_daily_{args.engine}.csv', index_col=0, parse_dates=True)
    lo, hi = (VAL_START, VAL_END) if args.period == 'val' else (pd.Timestamp('2021-01-01'), pd.Timestamp('2026-06-30'))
    cc = canon.loc[(canon.index >= lo) & (canon.index <= hi)]
    probs = cc[[f'pred_p_regime_{k}' for k in range(REGIME_K)]].values; actual = cc['hard_label'].values.astype(int)
    persist = np.eye(REGIME_K)[np.r_[actual[0], actual[:-1]]]
    E6 = {'brier_hmm': brier_multiclass(probs, actual), 'brier_persistence': brier_multiclass(persist, actual),
          'dm': diebold_mariano(((probs - np.eye(REGIME_K)[actual]) ** 2).sum(1), ((persist - np.eye(REGIME_K)[actual]) ** 2).sum(1))}

    # --- E7 PSR/DSR (VAL does NOT increment n_trials; §10.4 counter is for the test look) ---
    counter = os.path.join('outputs', 'eval_fp1', 'n_trials.json')
    n_prior = json.load(open(counter))['n'] if os.path.exists(counter) else 3
    n_trials = max(len(paths), n_prior)   # informational for val; the test look does the real increment
    import scipy.stats as sps
    srd = {v: float(paths[v].mean() / (paths[v].std(ddof=1) + 1e-12)) for v in paths}
    vart = float(np.var(list(srd.values()), ddof=1)) if len(srd) > 1 else 0.0
    E7 = {}
    for v, p in paths.items():
        T = len(p); sk = float(sps.skew(p)); ku = float(sps.kurtosis(p, fisher=False))
        E7[v] = dict(sr_daily=srd[v], PSR=probabilistic_sharpe_ratio(srd[v], T, sk, ku, 0.0),
                     DSR=deflated_sharpe_ratio(srd[v], T, n_trials, vart, sk, ku), n_trials=n_trials,
                     note='VAL: n_trials informational, counter not incremented' if args.period == 'val' else 'TEST look')

    # ============ Rev 3.4 §3/§5 additions (aggregations, gates, attribution, ensemble) ============
    # §3.1 aggregations: blend (E1) / median-seed (headline) / per-seed compounded terminal log-wealth
    agg = {}
    for v in per_seed:
        pm = [perf_metrics(per_seed[v][i]) for i in range(len(per_seed[v]))]
        logw = np.array([np.log1p(per_seed[v][i]).sum() for i in range(len(per_seed[v]))])
        agg[v] = {**{f'median_{k}': float(np.median([p[k] for p in pm])) for k in METRICS},
                  'blend_Sharpe': float(perf_metrics(paths[v])['Sharpe']),
                  'compound_logwealth_mean': float(logw.mean()), 'compound_logwealth_median': float(np.median(logw)),
                  'compound_logwealth_std': float(logw.std()), 'compound_n_negative': int((logw < 0).sum())}
    pd.DataFrame(agg).T.to_csv(os.path.join(out_dir, 'E1_aggregations.csv'))

    # §5(iv) median-seed stress/non-stress mean-exposure ratio + §5(v) SELECTION-FAIL count
    stress_ratio_med, sel_fail = {}, {}
    for v, runs in raw.items():
        ratios = []
        for r in runs:
            L, hr = r['step_lev'], r['step_hr']
            s = L[hr == REGIME_K - 1].mean() if (hr == REGIME_K - 1).any() else np.nan
            n = L[hr != REGIME_K - 1].mean() if (hr != REGIME_K - 1).any() else np.nan
            if np.isfinite(s) and np.isfinite(n) and n > 1e-9:
                ratios.append(float(s / n))
        stress_ratio_med[v] = float(np.median(ratios)) if ratios else float('nan')
        sel_fail[v] = sum(int(json.load(open(mp)).get('selection_fail', False))
                          for sd in args.seeds if os.path.exists(mp := os.path.join(sweep_root, f'{v}_seed{sd}', 'metric.json')))

    # §3.5 P&L counterfactual attribution ladder (per seed daily, mean over seeds)
    book_ref = pd.Series(np.asarray(panel['book_ret'], float), index=pd.DatetimeIndex(panel['dates'])).reindex(ref).fillna(0.0).values
    cumlw = lambda x: float(np.log1p(np.clip(np.asarray(x, float), -0.999999, None)).sum())
    ladder = {}
    for v, runs in raw.items():
        rl = []
        for r in runs:
            al = lambda x: pd.Series(np.asarray(x, float), index=pd.DatetimeIndex(r['dates'])).reindex(ref).fillna(0.0).values
            Lt, risky, tc, fin, forced = al(r['daily_lev']), al(r['daily_risky']), al(r['daily_tc']), al(r['daily_fin']), al(r['daily_forced'])
            l0 = cumlw(book_ref); l1 = cumlw(Lt * book_ref); l2 = cumlw(risky)
            l3 = cumlw(risky - tc); l4 = cumlw(risky - tc + fin); l5 = cumlw(risky - tc + fin - forced)
            rl.append([l0, l1 - l0, l2 - l1, l3 - l2, l4 - l3, l5 - l4, cumlw(al(r['returns'])) - l5])
        M = np.array(rl).mean(0)
        ladder[v] = dict(zip(['L0_EWbook', 'L1_leverage_timing', 'L2_rotation', 'L3_txn_cost',
                              'L4_financing', 'L5_forced_sale', 'residual_drift'], [float(x) for x in M]))
    pd.DataFrame(ladder).T.to_csv(os.path.join(out_dir, 'attribution_ladder.csv'))

    # A-13 (ENHANCEMENT_PLAN §IV): attribution ladder v2 -- stress/non-stress split of every layer +
    # event-window slices (Q4-2018 grind, Feb-Mar 2020 COVID; both in the val window) + implied
    # financing-above-1x. v1 above retained one cycle for continuity.
    from src.attribution import attribution_ladder_v2, average_ladders_v2, LAYERS
    _iiref = pd.Series(np.arange(len(panel['dates'])), index=pd.DatetimeIndex(panel['dates'])).reindex(ref).astype(int).values
    _hard = np.asarray(panel['contemporaneous_hard_regime'], int)
    stress_ref = (_hard[_iiref] == REGIME_K - 1)
    event_windows = {'Q4_2018': ('2018-10-01', '2018-12-31'), 'COVID': ('2020-02-15', '2020-03-31')}
    ladder_v2 = {}
    for v, runs in raw.items():
        lds = []
        for r in runs:
            al = lambda x: pd.Series(np.asarray(x, float), index=pd.DatetimeIndex(r['dates'])).reindex(ref).fillna(0.0).values
            lds.append(attribution_ladder_v2(book_ref, al(r['daily_lev']), al(r['daily_risky']),
                                             al(r['daily_tc']), al(r['daily_fin']), al(r['daily_forced']),
                                             al(r['returns']), ref, stress_ref, event_windows))
        ladder_v2[v] = average_ladders_v2(lds)
    _recs = [dict(arm=v, layer=ly, mask=m, logwealth=ld[ly][m])
             for v, ld in ladder_v2.items() for ly in LAYERS for m in ld[ly]]
    pd.DataFrame(_recs).to_csv(os.path.join(out_dir, 'attribution_ladder_v2.csv'), index=False)

    # §3.6 ensemble-of-seeds strategy (one rollout per arm; averaged deterministic actions)
    _, env_cls, act_dim = resolve_arm('sleeves')
    ensemble_rows = {}
    for v in per_seed:
        actors = []
        for sd in args.seeds:
            bp = os.path.join(sweep_root, f'{v}_seed{sd}', 'best.pt')
            if not os.path.exists(bp):
                continue
            mp = os.path.join(sweep_root, f'{v}_seed{sd}', 'metric.json')
            ts = json.load(open(mp)).get('score_temperature', 1.0) if os.path.exists(mp) else 1.0
            odim = env_cls(panel, 'train', v, seed=0).obs_dim
            ag = SACAgent(odim, act_dim, torch.device('cpu'), buffer_size=1000, learning_starts=10**9,
                          action_mode='sleeve', alpha_mode=ALPHA_MODE, fixed_alpha=FIXED_ALPHA, score_temperature=ts)
            ag.load(bp, restore_training_state=False); actors.append(ag)
        if not actors:
            continue
        env = env_cls(panel, args.period, v, seed=0); obs = env.reset(); done = False; er, ed = [], []
        while not done:
            a = np.mean([ag.select_action(obs, deterministic=True, b_t=env.current_bt) for ag in actors], axis=0)
            obs, _, done, info = env.step(a)
            er.extend(list(info['daily_returns'])); ed.extend(list(info['daily_dates']))
        ensemble_rows[v] = {k: float(perf_metrics(align(np.array(er), ed))[k]) for k in METRICS}
        rows[f'{v}|ensemble'] = ensemble_rows[v]
    pd.DataFrame(rows).T.to_csv(os.path.join(out_dir, 'E1_performance_table.csv'))   # rewrite E1 incl. ensemble rows

    # §5 T-gate table (10-seed smoke gating)
    tgate = {}
    for v in per_seed:
        ms = agg[v]['median_Sharpe']
        thr_iv = 1.0 if v == 'none' else 0.9   # Rev 3.5 D-gate: none <= 1.0 (no perverse lever-into-stress); others <= 0.9
        c = {'i_median_sharpe>0': bool(ms > 0),
             'ii_full_window_exp>=0.25': bool(exp_fullwindow[v] >= 0.25),
             'iii_forced<=0.2_and_wipeout<=0.1': bool(forced_delev_frac[v] <= 0.2 and wipeout_frac[v] <= 0.1),
             f'iv_stress_nonstress_ratio<={thr_iv}': bool(np.isfinite(stress_ratio_med[v]) and stress_ratio_med[v] <= thr_iv),
             'v_selection_fail<=2': bool(sel_fail[v] <= 2)}
        tgate[v] = {'median_seed_Sharpe': ms, 'full_window_exposure': exp_fullwindow[v],
                    'ForcedDelevFrac': forced_delev_frac[v], 'ForcedDelevRate': forced_delev_rate[v],
                    'WipeoutFrac': wipeout_frac[v], 'stress_nonstress_ratio_median': stress_ratio_med[v],
                    'gate_iv_threshold': thr_iv, 'selection_fail_count': sel_fail[v],
                    **c, 'T_GATE_PASS': bool(all(c.values()))}
    json.dump(tgate, open(os.path.join(out_dir, 'T_gate.json'), 'w'), indent=2, default=float)

    out = {'theta': theta, 'IQM_sharpe': iqm_sharpe, 'E2_E3': E2, 'placebo': placebo,
           'E4_E4b': E4, 'E6_calibration': E6, 'E7_PSR_DSR': E7, 'L_responsiveness': l_resp,
           'stress_conditional_exposure': stress_exp, 'aggregations': agg, 'attribution_ladder': ladder,
           'attribution_ladder_v2': ladder_v2,
           'ensemble': ensemble_rows, 'T_gate': tgate, 'stress_nonstress_ratio_median': stress_ratio_med,
           'exposures': exposures, 'exposure_fullwindow': exp_fullwindow, 'exposure_traded': exp_traded,
           'freezes': freezes, 'forced_delev_frac': forced_delev_frac, 'forced_delev_rate': forced_delev_rate,
           'wipeout_frac': wipeout_frac}
    json.dump(out, open(os.path.join(out_dir, 'E2_E7_results.json'), 'w'), indent=2, default=float)
    print('E1:'); print(E1[METRICS + ['MeanExposure']].round(3).to_string())
    print(f'\ntheta p75={theta["p75"]:.4f} p90={theta["p90"]:.4f}')
    print('E2/E3 soft-hard:', E2.get('soft-hard'), '\n     soft-none:', E2.get('soft-none'))
    print('E6:', {k: round(E6[k], 4) if not isinstance(E6[k], dict) else E6[k]['dm'] for k in E6})
    print('L-responsiveness (corr of val L_t with own signal):', {v: {k: round(x, 3) for k, x in d.items()} for v, d in l_resp.items()})
    print('stress-conditional exposure (stress/nonstress/transition):', {v: {k: round(x, 2) for k, x in d.items()} for v, d in stress_exp.items()})
    print('\n=== T-GATE (Rev 3.4/3.5 sec5; none gate(iv)<=1.0, others<=0.9) ===')
    for v, g in tgate.items():
        iv_pass = g[f"iv_stress_nonstress_ratio<={g['gate_iv_threshold']}"]
        print(f"  {v:10s} PASS={g['T_GATE_PASS']}  medSharpe={g['median_seed_Sharpe']:+.3f}({g['i_median_sharpe>0']}) "
              f"fullExp={g['full_window_exposure']:.2f}({g['ii_full_window_exp>=0.25']}) "
              f"Forced={g['ForcedDelevFrac']:.1f}/Wipe={g['WipeoutFrac']:.1f}({g['iii_forced<=0.2_and_wipeout<=0.1']}) "
              f"s/ns={g['stress_nonstress_ratio_median']:.2f}<={g['gate_iv_threshold']}({iv_pass}) "
              f"selFail={g['selection_fail_count']}({g['v_selection_fail<=2']})")
    print('median-seed Sharpe:', {v: round(agg[v]['median_Sharpe'], 3) for v in agg})
    print('attribution ladder (log-wealth contribution per layer):', {v: {k: round(x, 3) for k, x in ladder[v].items()} for v in ladder})
    print('A-13 ladder v2 (L1 lev-timing / L2 rotation, stress|nonstress):',
          {v: {'L1': (round(ladder_v2[v]['L1_leverage_timing']['stress'], 3), round(ladder_v2[v]['L1_leverage_timing']['nonstress'], 3)),
               'L2': (round(ladder_v2[v]['L2_rotation']['stress'], 3), round(ladder_v2[v]['L2_rotation']['nonstress'], 3))} for v in ladder_v2})
    print(f'saved -> {out_dir}')


if __name__ == '__main__':
    main()
