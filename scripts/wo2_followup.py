#!/usr/bin/env python
"""WORK ORDER 2 follow-up -- per-seed dispersion + A-item reproductions.

NOT a second test look. Deterministic replay of the FROZEN checkpoints (deterministic=True,
restore_training_state=False -> byte-identical to evaluate_sleeves.py), mirroring eval_ckpt exactly.
Writes ONLY to outputs/wo2_followup/. Changes no existing artifact. macro_raw/hard are replayed on VAL
only (never on TEST) -- the standing constraint that a macro_raw/hard TEST look is a new gated look.

  python scripts/wo2_followup.py
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401 -- import BEFORE numpy/pandas (DLL clash workaround)
import numpy as np
import pandas as pd
from scipy import stats as sps
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.config import (ALPHA_MODE, FIXED_ALPHA, RF_DAILY, REGIME_K, SIGMA_STAR_SLEEVE,
                        TRAIN_END, VAL_START, VAL_END)
from src.stats import perf_metrics
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_rules import sleeve_calibration, matched_leverage_fn, ew_sleeve_weights
from src.rl.sleeve_env import SleevePortfolioEnv
from src.rl.bc import collect_rule_trajectory, clip_targets
from src.rl.train import resolve_arm
from src.rl.agent import SACAgent
from src.attribution import attribution_ladder_v2, LAYERS

SEEDS = list(range(1, 21))
STRESS = REGIME_K - 1
SWEEP = 'outputs/sweep_rev36/slv1/sac'
OUT = 'outputs/wo2_followup'
os.makedirs(OUT, exist_ok=True)
GATE_IV_THR = {'soft': 0.9, 'hard': 0.9, 'macro_raw': 0.9, 'none': 1.0}


def eval_ckpt(panel, variant, seed, period):
    """EXACT mirror of evaluate_sleeves.eval_ckpt (+ weekly bt/ret capture for the window/switch items)."""
    bp = os.path.join(SWEEP, f'{variant}_seed{seed}', 'best.pt')
    if not os.path.exists(bp):
        return None
    mp = os.path.join(SWEEP, f'{variant}_seed{seed}', 'metric.json')
    tau_s = json.load(open(mp)).get('score_temperature', 1.0) if os.path.exists(mp) else 1.0
    _, env_cls, act_dim = resolve_arm('sleeves')
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    agent = SACAgent(obs_dim, act_dim, torch.device('cpu'), buffer_size=1000, learning_starts=10**9,
                     action_mode='sleeve', alpha_mode=ALPHA_MODE, fixed_alpha=FIXED_ALPHA,
                     score_temperature=tau_s)
    agent.load(bp, restore_training_state=False)
    env = env_cls(panel, period, variant, seed=seed)
    obs = env.reset(); done = False
    daily, ddts = [], []
    step_lev, step_hr = [], []
    wk_date, wk_bt, wk_ret = [], [], []
    dlev, drisky, dtc, dfin, dforced = [], [], [], [], []
    while not done:
        di = env.weeks[env.week_ptr][0]
        bt = float(env.current_bt)
        dec_date = pd.Timestamp(panel['dates'][di])
        a = agent.select_action(obs, deterministic=True, b_t=env.current_bt)
        obs, _, done, info = env.step(a)
        daily.extend(list(info['daily_returns'])); ddts.extend(list(info['daily_dates']))
        step_lev.append(float(info['leverage'])); step_hr.append(int(info['hard_regime']))
        wk_date.append(dec_date); wk_bt.append(bt); wk_ret.append(float(info['portfolio_return']))
        dlev.extend(list(info['daily_leverage'])); drisky.extend(list(info['daily_risky_pnl']))
        dtc.extend(list(info['daily_tc'])); dfin.extend(list(info['daily_financing']))
        dforced.extend(list(info['daily_forced']))
    return dict(returns=np.array(daily), dates=pd.DatetimeIndex(ddts),
                step_lev=np.array(step_lev), step_hr=np.array(step_hr),
                wk_date=pd.DatetimeIndex(wk_date), wk_bt=np.array(wk_bt), wk_ret=np.array(wk_ret),
                daily_lev=np.array(dlev), daily_risky=np.array(drisky), daily_tc=np.array(dtc),
                daily_fin=np.array(dfin), daily_forced=np.array(dforced),
                mean_exposure=float(np.mean(step_lev)))


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t = sps.ttest_rel(a, b)
    try:
        w = sps.wilcoxon(a, b).pvalue
    except Exception:
        w = float('nan')
    return dict(mean_delta=float(d.mean()), sd_delta=float(d.std(ddof=1)), median_delta=float(np.median(d)),
                t=float(t.statistic), p=float(t.pvalue), wilcoxon_p=float(w),
                a_wins=int((a > b).sum()), n=int(len(a)))


def main():
    results = {}
    panel = build_sleeve_panel(engine_tag='slv1')
    grid = pd.DatetimeIndex(panel['dates'])

    # ============================ PART A ============================
    # --- A1: b_t 0.95-ceiling fraction over train ---
    book_vol21 = np.asarray(panel['book_vol21'], float)
    ti = panel['train_idx']; ti = ti[ti >= panel['valid_start_idx']]
    # train decision weeks (ISO-week first-days), reusing the env's weekly grouping on the train period
    env_tr = SleevePortfolioEnv(panel, 'train', 'none', seed=0, episode_length_weeks=10**9)
    dec_days = np.array([w[0] for w in env_tr.weeks], int)
    vt_dec = SIGMA_STAR_SLEEVE / book_vol21[dec_days]
    vt_all = SIGMA_STAR_SLEEVE / book_vol21[ti]
    a1 = dict(
        frac_ceiling_train_decision_weeks=float((vt_dec >= 0.95).mean()),
        n_decision_weeks=int(len(dec_days)),
        frac_ceiling_all_train_days=float((vt_all >= 0.95).mean()),
        n_all_train_days=int(len(ti)),
        note='b_t hits its 0.95 ceiling when VolTarget = sigma*/book_vol21 >= 0.95')
    results['A1_bt_ceiling'] = a1

    # --- A2: post-b_t effective vol vs sigma* and EW-sleeve L=1 vol ---
    # book_ret is the availability-EW book simple return; b_t = clip(clip(sigma*/book_vol21,0,1),0.05,0.95)
    book_ret = np.asarray(panel['book_ret'], float)
    bt_series = np.clip(np.clip(SIGMA_STAR_SLEEVE / np.where(book_vol21 > 1e-12, book_vol21, np.nan), 0, 1), 0.05, 0.95)
    # over train days with a finite b_t
    m = np.isfinite(bt_series)
    ti_m = ti[np.isfinite(bt_series[ti])]
    log_bt_book = np.log1p(bt_series[ti_m] * book_ret[ti_m])       # baseline-scaled book log return
    log_book_L1 = np.log1p(book_ret[ti_m])                          # EW-sleeve L=1 book log return
    a2 = dict(
        sigma_star=float(SIGMA_STAR_SLEEVE),
        vol_post_bt_train=float(np.std(log_bt_book, ddof=1)),
        vol_ew_sleeve_L1_train=float(np.std(log_book_L1, ddof=1)),
        reduction_vs_sigma_star_pct=float(100 * (SIGMA_STAR_SLEEVE - np.std(log_bt_book, ddof=1)) / SIGMA_STAR_SLEEVE),
        reduction_vs_L1_pct=float(100 * (np.std(log_book_L1, ddof=1) - np.std(log_bt_book, ddof=1)) / np.std(log_book_L1, ddof=1)),
        n_train_days=int(len(ti_m)),
        note='post-b_t = std(log(1+b_t*book_ret)); L1 = std(log(1+book_ret)); sigma* is the frozen R4-B constant')
    results['A2_post_bt_vol'] = a2

    # --- A3: BC teacher exposure MAE vs none over the 652 train decision weeks ---
    calib = sleeve_calibration(panel)
    teacher_L = {}
    for v in ('soft', 'hard', 'none', 'macro_raw'):
        _, A, B = collect_rule_trajectory(panel, 'none' if v == 'macro_raw' else v, calib)
        # macro_raw shares none's base obs + rule; its teacher leverage == none's (per bc.macro_raw_from_none)
        teacher_L[v] = A[:, -1].astype(float)   # raw (unclipped) matched-rule leverage target
    # clipped-target variant (u-space clip at 0.85)
    teacher_L_clipped = {}
    for v in ('soft', 'hard', 'none', 'macro_raw'):
        _, A, B = collect_rule_trajectory(panel, 'none' if v == 'macro_raw' else v, calib)
        Ac, _ = clip_targets(A, B)
        teacher_L_clipped[v] = Ac[:, -1].astype(float)
    a3 = dict(n_decision_weeks=int(len(teacher_L['none'])))
    for v in ('soft', 'hard', 'macro_raw'):
        a3[f'MAE_{v}_vs_none_raw'] = float(np.mean(np.abs(teacher_L[v] - teacher_L['none'])))
        a3[f'MAE_{v}_vs_none_clipped'] = float(np.mean(np.abs(teacher_L_clipped[v] - teacher_L_clipped['none'])))
    a3['note'] = 'mean|teacher_L_arm - teacher_L_none| over train decision weeks; raw = unclipped matched rule, clipped = u-space 0.85 BC target'
    results['A3_bc_teacher_mae'] = a3

    # --- A4 baseline stress/nonstress ratio (matched-rule teacher b_t path) train + val ---
    # T-gate(iv) reference = the FROZEN baseline (L=b_t, EW sleeves) stress/nonstress mean-exposure ratio.
    hard_daily = np.asarray(panel['contemporaneous_hard_regime'], int)
    def baseline_ratio(period_idx):
        idx = period_idx[period_idx >= panel['valid_start_idx']]
        bt = bt_series[idx]; hr = hard_daily[idx]
        s = np.nanmean(bt[hr == STRESS]); n = np.nanmean(bt[hr != STRESS])
        return float(s / n)
    results['A4_baseline_ratio'] = dict(
        train=baseline_ratio(panel['train_idx']), val=baseline_ratio(panel['val_idx']),
        note='stress/nonstress mean-exposure ratio of the frozen baseline (L=b_t) -- the T-gate(iv) reference')

    # ============================ PART B ============================
    def replay(arms, period):
        return {v: [r for sd in SEEDS if (r := eval_ckpt(panel, v, sd, period))] for v in arms}

    # reference grid for the test period (mirror evaluate_sleeves)
    def period_ref(period):
        idx = panel[f'{period}_idx']; idx = idx[idx >= panel['valid_start_idx']]
        return pd.DatetimeIndex(panel['dates'][idx]), idx

    ref_test, idx_test = period_ref('test')
    raw_test = replay(['soft', 'none'], 'test')
    for v in raw_test:
        assert len(raw_test[v]) == 20, f'{v} test: {len(raw_test[v])}/20'

    def align(returns, dates, ref, fill=0.0):
        return pd.Series(np.asarray(returns, float), index=pd.DatetimeIndex(dates)).reindex(ref).fillna(fill).values

    # per-seed daily leverage path aligned to ref (for switch study + window exposure)
    dlev_seed = {v: [align(r['daily_lev'], r['dates'], ref_test, 0.0) for r in raw_test[v]] for v in raw_test}
    dret_seed = {v: [align(r['returns'], r['dates'], ref_test, 0.0) for r in raw_test[v]] for v in raw_test}

    # ---- B1: per-seed switch-event exposure, days [0,+10] ----
    dmap = pd.Series(np.arange(len(grid)), index=grid)
    ii = dmap.reindex(ref_test).astype(int).values
    hr_ref = hard_daily[ii]
    switch_days = np.where(np.diff(hr_ref) != 0)[0] + 1
    n_switch = int(len(switch_days))
    rel = np.arange(-10, 21)
    # per-seed mean exposure profile + [0,+10] scalar
    b1_rows = []; win_scalar = {v: [] for v in raw_test}
    for v in raw_test:
        for si, path in enumerate(dlev_seed[v]):
            prof = []
            for s in switch_days:
                lo, hi = s - 10, s + 20
                if lo >= 0 and hi < len(ref_test):
                    prof.append(path[lo:hi + 1])
            prof = np.array(prof).mean(0)
            for k, val in zip(rel, prof):
                b1_rows.append(dict(seed=SEEDS[si], arm=v, rel_day=int(k), mean_exposure=float(val)))
            # [0,+10] window scalar
            w010 = prof[(rel >= 0) & (rel <= 10)].mean()
            win_scalar[v].append(float(w010))
    pd.DataFrame(b1_rows).to_csv(os.path.join(OUT, 'B1_switch_exposure_per_seed.csv'), index=False)
    b1 = dict(n_switch_days=n_switch,
              soft_mean_0to10=float(np.mean(win_scalar['soft'])), soft_sd_0to10=float(np.std(win_scalar['soft'], ddof=1)),
              none_mean_0to10=float(np.mean(win_scalar['none'])), none_sd_0to10=float(np.std(win_scalar['none'], ddof=1)),
              paired_soft_minus_none=paired(win_scalar['soft'], win_scalar['none']),
              soft_delevers_more_share=float(np.mean(np.array(win_scalar['soft']) < np.array(win_scalar['none']))))
    results['B1_switch_exposure'] = b1

    # ---- B2: per-seed L2_rotation (test) ----
    book_ref = pd.Series(np.asarray(panel['book_ret'], float), index=grid).reindex(ref_test).fillna(0.0).values
    stress_ref = (hard_daily[ii] == STRESS)
    event_windows = {'Q4_2018': ('2018-10-01', '2018-12-31'), 'COVID': ('2020-02-15', '2020-03-31')}
    l2 = {v: [] for v in raw_test}; ladders_full = {v: [] for v in raw_test}
    for v in raw_test:
        for r in raw_test[v]:
            al = lambda x: align(x, r['dates'], ref_test, 0.0)
            ld = attribution_ladder_v2(book_ref, al(r['daily_lev']), al(r['daily_risky']),
                                       al(r['daily_tc']), al(r['daily_fin']), al(r['daily_forced']),
                                       al(r['returns']), ref_test, stress_ref, event_windows)
            l2[v].append(ld['L2_rotation']['full']); ladders_full[v].append({ly: ld[ly]['full'] for ly in LAYERS})
    b2 = dict(
        soft_L2_mean=float(np.mean(l2['soft'])), soft_L2_sd=float(np.std(l2['soft'], ddof=1)),
        none_L2_mean=float(np.mean(l2['none'])), none_L2_sd=float(np.std(l2['none'], ddof=1)),
        soft_all_negative=bool(np.all(np.array(l2['soft']) < 0)), none_all_negative=bool(np.all(np.array(l2['none']) < 0)),
        paired_soft_minus_none=paired(l2['soft'], l2['none']),
        soft_rotation_beats_none_share=float(np.mean(np.array(l2['soft']) > np.array(l2['none']))))
    results['B2_L2_rotation'] = b2
    pd.DataFrame([dict(seed=SEEDS[i], arm=v, L2_rotation=l2[v][i]) for v in l2 for i in range(20)]
                 ).to_csv(os.path.join(OUT, 'B2_L2_rotation_per_seed.csv'), index=False)

    # ---- B3: per-seed 2022 stress window ----
    lo, hi = pd.Timestamp('2022-01-04'), pd.Timestamp('2022-09-30')
    wmsk = (ref_test >= lo) & (ref_test <= hi)
    b3_rows = []; wret = {v: [] for v in raw_test}; wdd = {v: [] for v in raw_test}; wexp = {v: [] for v in raw_test}
    for v in raw_test:
        for si in range(20):
            seg = dret_seed[v][si][wmsk]
            w = np.cumprod(1 + seg); rmx = np.maximum.accumulate(w)
            tr = float(w[-1] - 1); dd = float(((w - rmx) / rmx).min())
            ex = float(dlev_seed[v][si][wmsk].mean())
            wret[v].append(tr); wdd[v].append(dd); wexp[v].append(ex)
            b3_rows.append(dict(seed=SEEDS[si], arm=v, total_return=tr, worst_dd=dd, mean_exposure=ex))
    pd.DataFrame(b3_rows).to_csv(os.path.join(OUT, 'B3_window2022_per_seed.csv'), index=False)
    b3 = dict(
        soft_ret_mean=float(np.mean(wret['soft'])), soft_ret_sd=float(np.std(wret['soft'], ddof=1)),
        none_ret_mean=float(np.mean(wret['none'])), none_ret_sd=float(np.std(wret['none'], ddof=1)),
        paired_ret_soft_minus_none=paired(wret['soft'], wret['none']),
        soft_beats_none_ret_share=float(np.mean(np.array(wret['soft']) > np.array(wret['none']))),
        soft_exp_mean=float(np.mean(wexp['soft'])), none_exp_mean=float(np.mean(wexp['none'])),
        paired_exp_soft_minus_none=paired(wexp['soft'], wexp['none']),
        soft_lower_exp_share=float(np.mean(np.array(wexp['soft']) < np.array(wexp['none']))))
    results['B3_window2022'] = b3

    # ---- B5: per-seed main-table percentiles (test) ----
    METS = ['CAGR', 'Vol', 'CVaR', 'MaxDD', 'Calmar']
    b5 = {}; b5_rows = []
    for v in raw_test:
        pm = [perf_metrics(dret_seed[v][i]) for i in range(20)]
        for i in range(20):
            b5_rows.append(dict(seed=SEEDS[i], arm=v, **{k: pm[i][k] for k in ['CAGR', 'Vol', 'Sharpe', 'CVaR', 'MaxDD', 'Calmar']}))
        b5[v] = {}
        for k in METS:
            arr = np.array([p[k] for p in pm])
            b5[v][k] = dict(mean=float(arr.mean()), sd=float(arr.std(ddof=1)), median=float(np.median(arr)),
                            p05=float(np.percentile(arr, 5)), p95=float(np.percentile(arr, 95)))
    results['B5_main_table_percentiles'] = b5
    pd.DataFrame(b5_rows).to_csv(os.path.join(OUT, 'B5_per_seed_metrics_test.csv'), index=False)

    # ---- B7: per-seed terminal log-wealth (test) ----
    termlw = {v: [float(np.log1p(np.clip(dret_seed[v][i], -0.999999, None)).sum()) for i in range(20)] for v in raw_test}
    results['B7_terminal_logwealth'] = {
        v: dict(mean=float(np.mean(termlw[v])), sd=float(np.std(termlw[v], ddof=1)),
                median=float(np.median(termlw[v])), p05=float(np.percentile(termlw[v], 5)),
                p95=float(np.percentile(termlw[v], 95))) for v in termlw}
    # per-seed daily cumulative series
    cum_rows = []
    for v in raw_test:
        for i in range(20):
            cw = np.log1p(np.clip(dret_seed[v][i], -0.999999, None)).cumsum()
            for d, c in zip(ref_test, cw):
                cum_rows.append(dict(date=d.date(), arm=v, seed=SEEDS[i], cum_logwealth=float(c)))
    pd.DataFrame(cum_rows).to_csv(os.path.join(OUT, 'B7_cumlogwealth_per_seed_test.csv'), index=False)

    # ---- B6: per-seed stress/calm ratio + T-gate(iv) pass counts ----
    def ratios_and_pass(runs, thr):
        rr, passes = [], 0
        for r in runs:
            L, hr = r['step_lev'], r['step_hr']
            s = L[hr == STRESS].mean() if (hr == STRESS).any() else np.nan
            n = L[hr != STRESS].mean() if (hr != STRESS).any() else np.nan
            if np.isfinite(s) and np.isfinite(n) and n > 1e-9:
                ratio = float(s / n); rr.append(ratio); passes += int(ratio <= thr)
        return rr, passes
    # test: soft/none only (constraint: no hard/macro_raw test look)
    b6 = {'test': {}, 'val': {}}
    ratio_test = {}
    for v in ('soft', 'none'):
        rr, npass = ratios_and_pass(raw_test[v], GATE_IV_THR[v])
        ratio_test[v] = rr
        b6['test'][v] = dict(median_ratio=float(np.median(rr)), mean_ratio=float(np.mean(rr)),
                             threshold=GATE_IV_THR[v], n_pass=npass, n_seeds=len(rr))
    b6['test']['paired_ratio_soft_minus_none'] = paired(ratio_test['soft'], ratio_test['none'])
    b6['test']['note'] = 'hard/macro_raw excluded on TEST per the standing no-second-gated-look constraint'
    # val: all four arms
    raw_val = replay(['soft', 'hard', 'none', 'macro_raw'], 'val')
    ratio_val = {}
    for v in ('soft', 'hard', 'none', 'macro_raw'):
        rr, npass = ratios_and_pass(raw_val[v], GATE_IV_THR[v])
        ratio_val[v] = rr
        b6['val'][v] = dict(median_ratio=float(np.median(rr)), mean_ratio=float(np.mean(rr)),
                            threshold=GATE_IV_THR[v], n_pass=npass, n_seeds=len(rr))
    b6['val']['paired_ratio_soft_minus_none'] = paired(ratio_val['soft'], ratio_val['none'])
    results['B6_stress_calm_ratio'] = b6
    # per-seed ratio CSV
    rrows = []
    for per, rd in (('test', ratio_test), ('val', ratio_val)):
        for v in rd:
            for i, val in enumerate(rd[v]):
                rrows.append(dict(period=per, arm=v, seed=SEEDS[i], stress_calm_ratio=val,
                                  threshold=GATE_IV_THR[v], passes=int(val <= GATE_IV_THR[v])))
    pd.DataFrame(rrows).to_csv(os.path.join(OUT, 'B6_stress_calm_ratio_per_seed.csv'), index=False)

    json.dump(results, open(os.path.join(OUT, 'wo2_results.json'), 'w'), indent=2, default=float)
    print('=== WO2 follow-up complete ->', OUT)
    print(json.dumps(results, indent=2, default=lambda x: round(float(x), 5))[:4000])


if __name__ == '__main__':
    main()
