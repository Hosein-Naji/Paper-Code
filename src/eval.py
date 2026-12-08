"""Extracted from Final_Project_Code.ipynb (REVISION_PLAN.md Phase 6). Do not edit by hand;
edit the notebook or re-run scripts. Behavior-identical to the verified pipeline."""
import os
import json
import numpy as np
import pandas as pd
import torch
from .config import *
from .stats import *
from .rl.env import PortfolioEnv
from .rl.agent import SACAgent
from .rl.train import resolve_arm


# ---- Evaluation driver: read sweep outputs, evaluate on TEST, run E1-E6 ----
def _ew112_benchmark(panel, period='test'):
    import numpy as np
    idx = panel[f'{period}_idx']; idx = idx[idx >= panel['valid_start_idx']]
    r = np.expm1(panel['daily_returns'][idx]); av = panel['availability'][idx]  # SIMPLE returns (match agent)
    num = (r * av).sum(1); den = np.clip(av.sum(1), 1, None)
    return num / den

def _load_external_benchmark(dates, path='outputs/benchmark_oex.csv'):
    import os, numpy as np, pandas as pd
    if not os.path.exists(path):
        return None
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    return s.reindex(pd.DatetimeIndex(dates)).pct_change().fillna(0.0).values

def _eval_agent(algo, obs_dim, act_dim, dev, arm, score_temperature=None):
    """Light factory for loading best.pt at evaluation time (matches the training factory).
    Iteration-4: score_temperature (tau_s) MUST match training, else the deterministic softmax
    book is wrong (a tau_s=2-trained actor decoded at tau_s=1 produces a different portfolio)."""
    algo = str(algo).lower()
    if algo == 'sac':
        return SACAgent(obs_dim, act_dim, dev, buffer_size=1000, learning_starts=10**9,
                        action_mode='sizer' if arm == 'sizer' else 'full',
                        alpha_mode=ALPHA_MODE, fixed_alpha=FIXED_ALPHA,
                        score_temperature=score_temperature)
    if algo == 'ppo':
        from .rl.ppo import PPOAgent
        return PPOAgent(obs_dim, act_dim, dev)
    from .rl.td3 import TD3Agent
    return TD3Agent(obs_dim, act_dim, dev, params=dict(buffer_size=1000, learning_starts=10**9))


def evaluate_checkpoint(panel, variant, seed, sweep_root, period='test', arm=None, algo='sac',
                        score_temperature=None):
    import os, json, numpy as np
    arm, env_cls, act_dim = resolve_arm(arm)
    bp = os.path.join(sweep_root, f'{variant}_seed{seed}', 'best.pt')
    # Iteration-4: prefer the tau_s recorded in the seed's metric.json (future runs); fall back to
    # the passed score_temperature (CLI --tau-s for runs whose metric predates the field).
    if score_temperature is None:
        mp = os.path.join(sweep_root, f'{variant}_seed{seed}', 'metric.json')
        if os.path.exists(mp):
            score_temperature = json.load(open(mp)).get('score_temperature', None)
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    agent = _eval_agent(algo, obs_dim, act_dim, dev, arm, score_temperature=score_temperature)
    agent.load(bp, restore_training_state=False)
    env = env_cls(panel, period, variant, seed=seed)
    obs = env.reset(); done = False
    rets, exp, dates, regs, ftrig = [], [], [], [], []
    ruined = False
    n_freezes = 0
    while not done:
        a = agent.select_action(obs, deterministic=True)
        obs, _, done, info = env.step(a)
        rets.append(info['portfolio_return']); exp.append(info['gross_exposure'])
        dates.append(info['date']); regs.append(info['hard_regime'])
        ftrig.append(bool(info.get('freeze_triggered', False)))
        ruined = info.get('ruined', False)
        n_freezes = info.get('n_freezes', 0)
    return dict(returns=np.array(rets), exposure=np.array(exp), dates=dates,
                hard_regime=np.array(regs), ruined=bool(ruined),
                freeze_triggered=np.array(ftrig, dtype=bool), n_freezes=int(n_freezes))


def absorbing_rule_sharpe(returns, freeze_triggered):
    """FP-1 secondary continuity metric (v5 1.1 spec): the same path truncated at the FIRST
    0.35 breach (returns zeroed afterwards) reproduces the v4 absorbing-stop semantics."""
    r = np.asarray(returns, float).copy()
    ft = np.asarray(freeze_triggered, bool)
    if ft.any():
        first = int(np.argmax(ft))
        r[first + 1:] = 0.0
    sd = r.std(ddof=1)
    if len(r) < 2 or sd < 1e-6:
        return 0.0
    return float(np.clip(r.mean() / sd * np.sqrt(252), -20.0, 20.0))

def run_full_evaluation(panel, sweep_root=None, seeds=None, variants=('soft', 'hard', 'none'),
                        out_dir=None, canon=None,
                        arm=None, period='test', algo='sac', score_temperature=None):
    import os, json, numpy as np, pandas as pd
    arm, _, _ = resolve_arm(arm)
    assert period in ('test', 'holdout'), f"period must be 'test' or 'holdout', got {period!r}"
    # arm-coherent defaults (reviewer finding: a bare call must never mix sizer decoding with v3 roots)
    if sweep_root is None:
        if arm == 'full_portfolio':
            sweep_root = os.path.join(SWEEP_OUT_ROOT_FP, algo)
        else:
            sweep_root = SWEEP_OUT_ROOT_SIZER if arm == 'sizer' else SWEEP_OUT_ROOT
    if out_dir is None:
        if arm == 'full_portfolio':
            out_dir = os.path.join('outputs', 'eval_fp1', algo)
        else:
            out_dir = 'outputs/eval_v4' if arm == 'sizer' else 'outputs/eval'
    if canon is None:
        # regime-conditional tables / E4 / E6 use the engine the arm actually consumes
        canon = ('outputs/regime_primary_daily_joint.csv' if arm == 'full_portfolio'
                 else 'outputs/regime_primary_weekly_joint.csv')
    if seeds is None:
        seeds = SEEDS
    os.makedirs(out_dir, exist_ok=True)

    # FP-1 §1/§7: n_trials = logged count of GATED test evaluations (append-only run log)
    n_trials_gated = None
    if arm == 'full_portfolio' and period == 'test':
        import datetime as _dt
        counter_path = os.path.join('outputs', 'eval_fp1', 'n_trials.json')
        os.makedirs(os.path.dirname(counter_path), exist_ok=True)
        n_trials_gated = (json.load(open(counter_path))['n'] if os.path.exists(counter_path) else 0) + 1
        _tmpc = counter_path + '.tmp'
        json.dump({'n': n_trials_gated}, open(_tmpc, 'w')); os.replace(_tmpc, counter_path)
        with open(os.path.join('outputs', 'run_log_fp1.md'), 'a', encoding='utf-8') as f:
            f.write(f"| {_dt.datetime.now().isoformat(timespec='seconds')} | TEST-EVAL | "
                    f"algo={algo} sweep_root={sweep_root} | n_trials={n_trials_gated} |\n")

    raw = {}
    for v in variants:
        runs = [evaluate_checkpoint(panel, v, sd, sweep_root, period=period, arm=arm, algo=algo,
                                    score_temperature=score_temperature)
                for sd in seeds
                if os.path.exists(os.path.join(sweep_root, f'{v}_seed{sd}', 'best.pt'))]
        if runs:
            raw[v] = runs
    if not raw:
        raise RuntimeError(f'no checkpoints found under {sweep_root}')
    # date-align all runs to a common index (ruined runs end early -> post-ruin filled 0 = out of market)
    full_idx = pd.DatetimeIndex(sorted(set().union(
        *[set(pd.DatetimeIndex(r['dates'])) for runs in raw.values() for r in runs])))

    def _align(arr, dts, fill=0.0):
        return pd.Series(np.asarray(arr, float), index=pd.DatetimeIndex(dts)).reindex(full_idx).fillna(fill).values

    per_seed, paths, exposures, exp_paths, ruin_freq = {}, {}, {}, {}, {}
    for v, runs in raw.items():
        rmat = np.vstack([_align(r['returns'], r['dates'], 0.0) for r in runs])
        emat = np.vstack([_align(r['exposure'], r['dates'], 0.0) for r in runs])
        per_seed[v] = rmat
        paths[v] = rmat.mean(0)                     # seed-averaged daily test path
        exp_paths[v] = emat.mean(0)
        exposures[v] = float(emat.mean())
        ruin_freq[v] = float(np.mean([r['ruined'] for r in runs]))
    dates_ref = full_idx

    # --- E1 performance table (variants + benchmarks) ---
    bench = {'EW-112': _ew112_benchmark(panel, period)}
    oex = _load_external_benchmark(dates_ref) if dates_ref is not None else None
    if oex is not None:
        bench['^OEX'] = oex
    rows = {}
    for v, p in paths.items():
        m = perf_metrics(p); m['MeanExposure'] = exposures[v]
        m['Sharpe_seed_std'] = float(np.std([perf_metrics(per_seed[v][i])['Sharpe'] for i in range(len(per_seed[v]))]))
        if arm == 'full_portfolio':   # FP-1 E1 extras: freeze counts + absorbing continuity metric
            m['MeanFreezes'] = float(np.mean([r['n_freezes'] for r in raw[v]]))
            m['AbsorbingSharpe'] = float(np.mean([
                absorbing_rule_sharpe(r['returns'], r['freeze_triggered']) for r in raw[v]]))
        rows[v] = m
    for bname, br in bench.items():
        n = min(len(br), len(next(iter(paths.values())))) if paths else len(br)
        m = perf_metrics(br[-n:]); m['MeanExposure'] = np.nan; m['Sharpe_seed_std'] = np.nan
        rows[bname] = m

    # --- rule baselines in E1, executed through the ARM'S OWN env (identical mechanics) ---
    baseline_aligned = {}
    if arm in ('sizer', 'full_portfolio'):
        if arm == 'full_portfolio':
            from .baselines import fp_baseline_paths as _bp
        else:
            from .baselines import baseline_paths as _bp
        b_runs, b_calib = _bp(panel, period)
        json.dump(b_calib, open(os.path.join(out_dir, 'baseline_calibration.json'), 'w'), indent=2)
        for bname, b in b_runs.items():
            baseline_aligned[bname] = _align(b['returns'], b['dates'], 0.0)
            m = perf_metrics(baseline_aligned[bname])
            m['MeanExposure'] = float(np.mean(b['leverage'])); m['Sharpe_seed_std'] = np.nan
            if arm == 'full_portfolio':
                m['MeanFreezes'] = float(b.get('n_freezes', 0))
            rows[bname] = m
        results_baselines = {n_: {'ruined': b_runs[n_]['ruined'],
                                  'mean_leverage': float(np.mean(b_runs[n_]['leverage']))}
                             for n_ in b_runs}
    table = pd.DataFrame(rows).T
    table.to_csv(os.path.join(out_dir, 'E1_performance_table.csv'))

    # FP-1 §1: 2026H1 sub-window E1 (no prior evaluations of any kind on this window)
    if arm == 'full_portfolio' and period == 'test':
        h1 = full_idx >= pd.Timestamp('2026-01-01')
        if h1.sum() > 10:
            rows_h1 = {}
            for v, p in paths.items():
                m = perf_metrics(p[h1]); m['MeanExposure'] = float(exp_paths[v][h1].mean())
                rows_h1[v] = m
            for bname, br in bench.items():
                br_al = br[-len(full_idx):] if len(br) >= len(full_idx) else br
                if len(br_al) == len(full_idx):
                    rows_h1[bname] = perf_metrics(br_al[h1])
            for bname, br in baseline_aligned.items():
                rows_h1[bname] = perf_metrics(br[h1])
            pd.DataFrame(rows_h1).T.to_csv(os.path.join(out_dir, 'E1_performance_table_2026H1.csv'))

    results = {'E1_table': table, 'exposures': exposures, 'ruin_frequency': ruin_freq, 'arm': arm}
    if baseline_aligned:
        results['baselines'] = results_baselines

    # --- v2 PRIMARY readout: regime-conditional exposure/return + leverage usage ---
    creg = pd.read_csv(canon, index_col=0, parse_dates=True)
    reg_daily = creg['hard_label'].reindex(full_idx, method='ffill').fillna(0).astype(int).values
    Kr = int(creg['hard_label'].max()) + 1
    names = ['calm', 'correction', 'stress'][:Kr]
    regime_rows = {}
    for v in paths:
        ep, rp = exp_paths[v], paths[v]
        d = {'mean_exposure': float(ep.mean()), 'frac_time_levered_gt1': float((ep > 1.0).mean()),
             'max_exposure': float(ep.max()), 'ruin_freq': ruin_freq[v]}
        # v4 primary readout 1 includes regime-conditional DRAWDOWN (worst within-segment)
        segdd = regime_segment_max_drawdown(rp, reg_daily, Kr)
        for rg, nm in enumerate(names):
            mask = reg_daily == rg
            if mask.sum() > 0:
                d[f'exposure_{nm}'] = float(ep[mask].mean())
                d[f'ret_{nm}'] = float(rp[mask].mean())
                d[f'dd_{nm}'] = float(segdd.get(rg, np.nan))
        regime_rows[v] = d
    results['regime_conditional'] = pd.DataFrame(regime_rows).T
    results['regime_conditional'].to_csv(os.path.join(out_dir, 'regime_conditional_exposure.csv'))
    if 'soft' in exp_paths and 'hard' in exp_paths and (reg_daily == Kr - 1).sum() > 0:
        st = reg_daily == Kr - 1
        results['stress_exposure_soft_minus_hard'] = float(exp_paths['soft'][st].mean() - exp_paths['hard'][st].mean())

    # --- FP-1 §7.1 (Iteration-5b): transition-vs-calm CONDITIONAL tables. Threshold theta =
    # ||dp||_1 p75 fixed on TRAIN+VAL (leakage-safe), applied to the test path. Full E1 metric
    # set per variant on each subset -> where the soft-in-uncertainty thesis must appear. ---
    if arm == 'full_portfolio' and 'fp_dp_l1' in panel:
        dp_all = np.asarray(panel['fp_dp_l1'], float)
        tv = np.r_[panel['train_idx'], panel['val_idx']]
        tv = tv[tv >= panel['valid_start_idx']]
        theta = float(np.quantile(dp_all[tv], 0.75))
        dmap = pd.Series(np.arange(len(panel['dates'])), index=pd.DatetimeIndex(panel['dates']))
        ii = dmap.reindex(full_idx).dropna().astype(int).values
        trans = dp_all[ii] > theta if len(ii) == len(full_idx) else np.zeros(len(full_idx), bool)
        cond_rows = {}
        for v in paths:
            for lab, msk in (('transition', trans), ('calm', ~trans)):
                if msk.sum() > 5:
                    m = perf_metrics(paths[v][msk])
                    cond_rows[f'{v}_{lab}'] = {**m, 'n_days': int(msk.sum())}
        results['transition_conditional'] = pd.DataFrame(cond_rows).T
        results['transition_conditional'].to_csv(os.path.join(out_dir, 'transition_conditional_table.csv'))
        results['transition_theta'] = theta
        # E4b: downside/drawdown-LHS transition regression (min(0, diff) ~ ||dp||_1 + book_vol21, HAC)
        if 'soft' in paths and len(ii) == len(full_idx):
            X = np.column_stack([dp_all[ii], np.asarray(panel['book_vol21'], float)[ii]])
            e4b = {'regressors': ['const', 'dp_l1', 'book_vol21'], 'theta': theta}
            for other in ('hard', 'none'):
                if other in paths:
                    down = np.minimum(paths['soft'] - paths[other], 0.0)   # downside of the diff
                    e4b[f'soft-{other}_downside'] = hac_regression(down, X)
            results['E4b_downside_regression'] = e4b

    # --- IQM (interquartile mean) + bootstrap CI of per-seed Sharpe (Agarwal et al. 2021) ---
    def _iqm(x):
        x = np.sort(np.asarray(x, float)); n = len(x); k = n // 4
        return float(x[k:n - k].mean()) if n - 2 * k > 0 else float(x.mean())
    _rng = np.random.default_rng(0); iqm = {}
    for v in per_seed:
        sh = np.array([perf_metrics(per_seed[v][i])['Sharpe'] for i in range(per_seed[v].shape[0])])
        boot = [_iqm(_rng.choice(sh, len(sh), replace=True)) for _ in range(2000)]
        iqm[v] = {'iqm_sharpe': _iqm(sh), 'ci_lo': float(np.percentile(boot, 2.5)),
                  'ci_hi': float(np.percentile(boot, 97.5)), 'n_seeds': int(len(sh))}
    results['IQM_sharpe'] = iqm

    # --- E7 multiplicity: Probabilistic + Deflated Sharpe (Bailey & Lopez de Prado 2014).
    # DSR deflates each variant's path Sharpe by the expected max Sharpe under the null of
    # n_trials = the RL variants examined in this run (selection-across-variants correction);
    # var_trials = variance of the per-period path Sharpes across those variants. ---
    import scipy.stats as _sps
    _sr_daily = {v: float(paths[v].mean() / (paths[v].std(ddof=1) + 1e-12)) for v in paths}
    _var_trials = float(np.var(list(_sr_daily.values()), ddof=1)) if len(_sr_daily) > 1 else 0.0
    # FP-1 §1: n_trials = the LOGGED count of gated test evaluations (>= variants in this run)
    _ntr = max(len(_sr_daily), int(n_trials_gated or 0))
    psr_dsr = {}
    for v, p in paths.items():
        T = len(p)
        sk = float(_sps.skew(p)); ku = float(_sps.kurtosis(p, fisher=False))
        psr_dsr[v] = {
            'sr_daily': _sr_daily[v],
            'PSR_vs0': probabilistic_sharpe_ratio(_sr_daily[v], T, skew=sk, kurt=ku, sr_benchmark=0.0),
            'DSR': deflated_sharpe_ratio(_sr_daily[v], T, n_trials=_ntr,
                                         var_trials=_var_trials, skew=sk, kurt=ku),
            'n_trials': _ntr,
        }
    results['E7_PSR_DSR'] = psr_dsr

    # --- E2 + E3: Sharpe-difference tests + bootstrap CIs (primary: soft vs none) ---
    if 'soft' in paths:
        comps = {}
        for other in ['none', 'hard']:
            if other in paths:
                comps[f'soft-{other}'] = sharpe_diff_test(paths['soft'], paths[other])
        comps['soft-EW112'] = sharpe_diff_test(paths['soft'], bench['EW-112'][-len(paths['soft']):])
        # FP-1 §7: every RL variant vs EW-112 (none-EW112 is a named comparison)
        for v_ in ('hard', 'none'):
            if v_ in paths:
                comps[f'{v_}-EW112'] = sharpe_diff_test(paths[v_], bench['EW-112'][-len(paths[v_]):])
        # v4 secondary readout: does the RL sizer beat the pre-registered RULES? (DESIGN_v4.md item 10)
        for bname in ('VolTarget', 'HardRegimeKelly', 'SoftRegimeKelly', 'FixedKelly'):
            if bname in baseline_aligned:
                comps[f'soft-{bname}'] = sharpe_diff_test(paths['soft'], baseline_aligned[bname])
        # 1.2: rule-vs-rule comparisons (Hard/Soft RegimeKelly vs VolTarget; Soft vs Hard)
        for a, b in (('SoftRegimeKelly', 'HardRegimeKelly'), ('SoftRegimeKelly', 'VolTarget'),
                    ('HardRegimeKelly', 'VolTarget')):
            if a in baseline_aligned and b in baseline_aligned:
                comps[f'{a}-{b}'] = sharpe_diff_test(baseline_aligned[a], baseline_aligned[b])
                both_ab = np.column_stack([baseline_aligned[a], baseline_aligned[b]])
                def _sr_diff_ab(arr):
                    f = lambda x: x.mean() / (x.std() + 1e-12)
                    return f(arr[:, 0]) - f(arr[:, 1])
                comps[f'{a}-{b}_bootstrapCI'] = stationary_bootstrap_ci(both_ab, _sr_diff_ab,
                                                                       mean_block=20, B=2000)
        # block-bootstrap CI on the soft-none daily Sharpe-difference path
        if 'none' in paths:
            both = np.column_stack([paths['soft'], paths['none']])
            def _sr_diff(a):
                f = lambda x: x.mean() / (x.std() + 1e-12)
                return f(a[:, 0]) - f(a[:, 1])
            comps['soft-none_bootstrapCI'] = stationary_bootstrap_ci(both, _sr_diff, mean_block=20, B=2000)
        results['E2_E3'] = comps

    # --- E4: transition analysis ---
    if arm == 'full_portfolio' and 'soft' in paths and 'fp_dp_l1' in panel:
        # FP-1 §7: CONTINUOUS transition regression diff_t ~ ||dp||_1 + book_vol21, HAC SEs
        dmap = pd.Series(np.arange(len(panel['dates'])), index=pd.DatetimeIndex(panel['dates']))
        ii = dmap.reindex(full_idx).dropna().astype(int).values
        X = np.column_stack([np.asarray(panel['fp_dp_l1'], float)[ii],
                             np.asarray(panel['book_vol21'], float)[ii]])
        reg = {'regressors': ['const', 'dp_l1', 'book_vol21']}
        for other in ('hard', 'none'):
            if other in paths and len(ii) == len(full_idx):
                reg[f'soft-{other}'] = hac_regression(paths['soft'] - paths[other], X)
        results['E4_transition_regression'] = reg
    elif 'soft' in paths and 'hard' in paths and dates_ref is not None:
        # v4 pre-registered threshold DiD (weekly-engine arms)
        c = pd.read_csv(canon, index_col=0, parse_dates=True)
        thr = preregistered_entropy_threshold(c.loc[c.index <= '2019-12-31', 'entropy_forecast'], 0.75)
        ent_daily = c['entropy_forecast'].reindex(pd.DatetimeIndex(dates_ref), method='ffill').values
        mask = ent_daily >= thr
        diff = paths['soft'] - paths['hard']
        results['E4_DiD'] = transition_did(diff, mask, mean_block=20, B=2000)
        results['E4_DiD']['threshold'] = thr

    # --- E5: paired Wilcoxon across seeds (soft vs none) ---
    if 'soft' in per_seed and 'none' in per_seed and per_seed['soft'].shape[0] >= 6:
        ss = [perf_metrics(per_seed['soft'][i])['Sharpe'] for i in range(per_seed['soft'].shape[0])]
        ns = [perf_metrics(per_seed['none'][i])['Sharpe'] for i in range(per_seed['none'].shape[0])]
        results['E5_wilcoxon'] = paired_wilcoxon(ss, ns)
    else:
        results['E5_wilcoxon'] = 'skipped: needs >=6 seeds (underpowered note in plan)'

    # --- E6: HMM native-forecast calibration on the TEST window + DM vs persistence ---
    c = pd.read_csv(canon, index_col=0, parse_dates=True)
    test_c = c.loc[c.index >= TEST_START]
    K = int(sum(col.startswith('pred_p_regime_') for col in c.columns))
    probs = test_c[[f'pred_p_regime_{k}' for k in range(K)]].values
    actual = test_c['hard_label'].values.astype(int)        # contemporaneous (filtered) regime as target
    persistence = np.eye(K)[np.r_[actual[0], actual[:-1]]]   # last week's regime as forecast
    results['E6_calibration'] = {
        'brier_hmm': brier_multiclass(probs, actual),
        'brier_persistence': brier_multiclass(persistence, actual),
        'dm_hmm_vs_persistence': diebold_mariano(((probs - np.eye(K)[actual]) ** 2).sum(1),
                                                 ((persistence - np.eye(K)[actual]) ** 2).sum(1)),
    }
    # exclude ALL DataFrames (E1_table, regime_conditional, transition_conditional) -- they are
    # written to their own CSVs; only JSON-serializable results go here
    dump_obj = {k: v for k, v in results.items() if not isinstance(v, pd.DataFrame)}
    json.dump(dump_obj, open(os.path.join(out_dir, 'E2_E6_results.json'), 'w'), indent=2, default=float)
    print('Saved E1 table ->', os.path.join(out_dir, 'E1_performance_table.csv'))
    return results