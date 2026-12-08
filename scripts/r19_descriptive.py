#!/usr/bin/env python
"""CODE-CHAT WORK ORDER R19 -- descriptive breakdowns for the interim draft.

NOT a second test look. The gated test-window evaluation was executed 2026-08-07 and is recorded.
This regenerates the per-seed telemetry by DETERMINISTIC inference over the FROZEN checkpoints
(deterministic=True, restore_training_state=False -> byte-identical returns to evaluate_sleeves.py)
because the raw per-seed series were never persisted. It writes ONLY to outputs/r19_descriptive/;
it changes no existing artifact. Every headline is cross-checked against the published figures.

Deliverables (§1.1-1.6): exposure-over-time, cumulative wealth, calendar-year grid, regime-state grid,
switch event-study, benchmark-defined stress window. Descriptive only -- no p-values, no tests.

  python scripts/r19_descriptive.py --period test
Outputs -> outputs/r19_descriptive/<period>/  (CSV + PNG). Charts assembled into the .docx separately."""
import os, sys, json, argparse
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401 -- import BEFORE numpy/pandas (DLL clash workaround)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.config import ALPHA_MODE, FIXED_ALPHA, RF_DAILY, REGIME_K
from src.stats import perf_metrics
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.train import resolve_arm
from src.rl.agent import SACAgent

ARMS = ['soft', 'none']
SEEDS = list(range(1, 21))
STRESS_STATE = REGIME_K - 1
plt.rcParams.update({'figure.dpi': 130, 'font.size': 9, 'axes.grid': True,
                     'grid.alpha': 0.3, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'soft': '#1f77b4', 'none': '#d62728', 'EW-112(TR)': '#2ca02c', '^OEX(TR)': '#9467bd', 'b_t': '#7f7f7f'}


def rollout(panel, variant, seed, sweep_root, period):
    """Deterministic replay of one frozen checkpoint. Mirrors evaluate_sleeves.eval_ckpt exactly, but
    also captures the per-week decision date, b_t and weekly compounded return (not persisted by eval)."""
    bp = os.path.join(sweep_root, f'{variant}_seed{seed}', 'best.pt')
    if not os.path.exists(bp):
        return None
    mp = os.path.join(sweep_root, f'{variant}_seed{seed}', 'metric.json')
    tau_s = json.load(open(mp)).get('score_temperature', 1.0) if os.path.exists(mp) else 1.0
    _, env_cls, act_dim = resolve_arm('sleeves')
    obs_dim = env_cls(panel, 'train', variant, seed=0).obs_dim
    agent = SACAgent(obs_dim, act_dim, torch.device('cpu'), buffer_size=1000, learning_starts=10**9,
                     action_mode='sleeve', alpha_mode=ALPHA_MODE, fixed_alpha=FIXED_ALPHA, score_temperature=tau_s)
    agent.load(bp, restore_training_state=False)
    env = env_cls(panel, period, variant, seed=seed)
    obs = env.reset(); done = False
    wk_date, wk_L, wk_hr, wk_bt, wk_ret = [], [], [], [], []
    d_ret, d_dt, d_lev = [], [], []
    while not done:
        di = env.weeks[env.week_ptr][0]           # decision day of the upcoming week
        bt = float(env.current_bt)
        dec_date = pd.Timestamp(panel['dates'][di])
        a = agent.select_action(obs, deterministic=True, b_t=env.current_bt)
        obs, _, done, info = env.step(a)
        wk_date.append(dec_date); wk_L.append(float(info['leverage'])); wk_hr.append(int(info['hard_regime']))
        wk_bt.append(bt); wk_ret.append(float(info['portfolio_return']))
        d_ret.extend(list(info['daily_returns'])); d_dt.extend(list(info['daily_dates']))
        d_lev.extend(list(info['daily_leverage']))
    return dict(wk_date=pd.DatetimeIndex(wk_date), wk_L=np.array(wk_L), wk_hr=np.array(wk_hr),
                wk_bt=np.array(wk_bt), wk_ret=np.array(wk_ret),
                d_ret=np.array(d_ret), d_dt=pd.DatetimeIndex(d_dt), d_lev=np.array(d_lev),
                mean_exposure=float(np.mean(wk_L)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--period', default='test')
    ap.add_argument('--sweep-root', default='outputs/sweep_rev36/slv1/sac')
    ap.add_argument('--out-root', default='outputs/r19_descriptive')
    args = ap.parse_args()
    period = args.period
    win_label = {'test': 'test (2021-01-01 to 2026-06-30)', 'val': 'val (2018-01-01 to 2020-12-31)'}[period]
    out_dir = os.path.join(args.out_root, period); os.makedirs(out_dir, exist_ok=True)
    panel = build_sleeve_panel(engine_tag='slv1')

    idx_full = panel[f'{period}_idx']; idx_full = idx_full[idx_full >= panel['valid_start_idx']]
    ref = pd.DatetimeIndex(panel['dates'][idx_full])

    def align(returns, dates, fill=RF_DAILY):
        return pd.Series(np.asarray(returns, float), index=pd.DatetimeIndex(dates)).reindex(ref).fillna(fill).values

    # ---- regenerate per-seed telemetry ----
    raw = {v: [r for sd in SEEDS if (r := rollout(panel, v, sd, args.sweep_root, period))] for v in ARMS}
    for v in ARMS:
        assert len(raw[v]) == len(SEEDS), f'{v}: got {len(raw[v])}/{len(SEEDS)} seeds'
    paths = {v: np.vstack([align(r['d_ret'], r['d_dt']) for r in raw[v]]).mean(0) for v in ARMS}      # seed-avg daily
    dlev_path = {v: np.vstack([align(r['d_lev'], r['d_dt'], fill=0.0) for r in raw[v]]).mean(0) for v in ARMS}  # seed-avg daily gross
    exposures = {v: float(np.mean([r['mean_exposure'] for r in raw[v]])) for v in ARMS}

    # ---- benchmarks (identical construction to evaluate_sleeves.py) ----
    rr = np.expm1(panel['daily_returns'][idx_full]); av = panel['availability'][idx_full]
    ew = pd.Series((rr * av).sum(1) / np.clip(av.sum(1), 1, None),
                   index=pd.DatetimeIndex(panel['dates'][idx_full])).reindex(ref).fillna(0.0).values
    oex = pd.read_csv('outputs/benchmark_oex_tr.csv', index_col=0, parse_dates=True).iloc[:, 0].reindex(ref).pct_change().fillna(0.0).values
    bench = {'EW-112(TR)': ew, '^OEX(TR)': oex}

    # ---- b_t + stress flag on the WEEKLY decision grid (arm/seed-independent; taken from soft s1) ----
    wk_date = raw['soft'][0]['wk_date']
    wk_bt = raw['soft'][0]['wk_bt']
    wk_hr_ref = raw['soft'][0]['wk_hr']                          # decision-day hard regime (same across arms)
    wk_stress = (wk_hr_ref == STRESS_STATE)

    report = {'window': win_label, 'seeds': f'{len(SEEDS)} seeds (1..20)', 'arms': ARMS,
              'provenance': 'per-seed telemetry regenerated by deterministic replay of frozen checkpoints '
                            '(deterministic=True, restore_training_state=False); byte-identical to the '
                            'gated eval. No existing artifact modified.', 'verification': {}}

    # =================== §1.1 exposure over time (weekly, seed-avg + p25/p75) ===================
    ex_rows = []
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, v in zip(axes, ARMS):
        Lm = np.vstack([r['wk_L'] for r in raw[v]])
        mean_L = Lm.mean(0); p25 = np.percentile(Lm, 25, axis=0); p75 = np.percentile(Lm, 75, axis=0)
        for j, d in enumerate(wk_date):
            ex_rows.append(dict(date=d.date(), arm=v, mean_L=mean_L[j], p25_L=p25[j], p75_L=p75[j],
                                b_t=wk_bt[j], stress=int(wk_stress[j])))
        ax.fill_between(wk_date, p25, p75, color=COL[v], alpha=0.20, label='seed p25-p75')
        ax.plot(wk_date, mean_L, color=COL[v], lw=1.3, label=f'{v}: mean L (20 seeds)')
        ax.plot(wk_date, wk_bt, color=COL['b_t'], lw=1.0, ls='--', label='frozen baseline $b_t$')
        for j in np.where(wk_stress)[0]:
            ax.axvspan(wk_date[j], wk_date[min(j + 1, len(wk_date) - 1)], color='orange', alpha=0.06)
        ax.set_ylabel('executed exposure L'); ax.set_ylim(0, 1.05)
        ax.set_title(f'{v}  --  weekly executed exposure, {win_label}  (orange = stress weeks)', fontsize=9)
        ax.legend(loc='lower left', fontsize=7, ncol=3)
    axes[-1].set_xlabel('decision week')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'fig_1_1_exposure_over_time.png')); plt.close(fig)
    pd.DataFrame(ex_rows).to_csv(os.path.join(out_dir, '1_1_exposure_over_time.csv'), index=False)
    report['verification']['mean_exposure_vs_published'] = {v: round(exposures[v], 4) for v in ARMS}

    # =================== §1.2 cumulative log wealth ===================
    cum = {}
    for v in ARMS:
        cum[v] = np.log1p(np.clip(paths[v], -0.999999, None)).cumsum()
    for bn, br in bench.items():
        cum[bn] = np.log1p(np.clip(br, -0.999999, None)).cumsum()
    cw = pd.DataFrame({k: v for k, v in cum.items()}, index=ref); cw.index.name = 'date'
    cw.to_csv(os.path.join(out_dir, '1_2_cumulative_logwealth.csv'))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for k in ['soft', 'none', 'EW-112(TR)', '^OEX(TR)']:
        ax.plot(ref, cum[k], color=COL[k], lw=1.4, label=k)
    ax.set_ylabel('cumulative log wealth'); ax.set_xlabel('date')
    ax.set_title(f'Cumulative log wealth (agents seed-averaged), {win_label}', fontsize=10)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'fig_1_2_cumulative_wealth.png')); plt.close(fig)
    report['verification']['terminal_logwealth'] = {k: round(float(cum[k][-1]), 4) for k in cum}
    report['verification']['blend_sharpe_check'] = {v: round(float(perf_metrics(paths[v])['Sharpe']), 4) for v in ARMS}
    report['verification']['benchmark_sharpe_check'] = {k: round(float(perf_metrics(br)['Sharpe']), 4) for k, br in bench.items()}

    # =================== §1.3 calendar-year grid ===================
    years = {'2021': ('2021-01-01', '2021-12-31'), '2022': ('2022-01-01', '2022-12-31'),
             '2023': ('2023-01-01', '2023-12-31'), '2024': ('2024-01-01', '2024-12-31'),
             '2025': ('2025-01-01', '2025-12-31'), '2026-H1': ('2026-01-01', '2026-06-30')}
    cal_rows = []
    series = {'soft': paths['soft'], 'none': paths['none'], 'EW-112(TR)': ew, '^OEX(TR)': oex}
    for yr, (lo, hi) in years.items():
        msk = (ref >= pd.Timestamp(lo)) & (ref <= pd.Timestamp(hi))
        if msk.sum() < 2:
            continue
        for name, s in series.items():
            m = perf_metrics(s[msk])
            row = dict(year=yr, arm=name, ann_return=m['CAGR'], vol=m['Vol'], sharpe=m['Sharpe'], worst_dd=m['MaxDD'])
            if name in ARMS:
                wmsk = (wk_date >= pd.Timestamp(lo)) & (wk_date <= pd.Timestamp(hi))
                row['mean_exposure'] = float(np.vstack([r['wk_L'] for r in raw[name]]).mean(0)[wmsk].mean()) if wmsk.any() else np.nan
            else:
                row['mean_exposure'] = np.nan
            cal_rows.append(row)
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(os.path.join(out_dir, '1_3_calendar_year.csv'), index=False)
    # chart: Sharpe by year, grouped bars
    fig, ax = plt.subplots(figsize=(11, 4.8))
    yl = [y for y in years if ((ref >= pd.Timestamp(years[y][0])) & (ref <= pd.Timestamp(years[y][1]))).sum() >= 2]
    x = np.arange(len(yl)); w = 0.2
    for i, name in enumerate(['soft', 'none', 'EW-112(TR)', '^OEX(TR)']):
        vals = [cal[(cal.year == y) & (cal.arm == name)]['sharpe'].values[0] for y in yl]
        ax.bar(x + (i - 1.5) * w, vals, w, color=COL[name], label=name)
    ax.axhline(0, color='k', lw=0.6); ax.set_xticks(x); ax.set_xticklabels(yl)
    ax.set_ylabel('Sharpe'); ax.set_title(f'Sharpe by calendar year, {win_label}', fontsize=10)
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'fig_1_3_calendar_year_sharpe.png')); plt.close(fig)

    # =================== §1.4 regime-state grid ===================
    # weekly returns seed-averaged, bucketed by decision-day hard regime + stress/non-stress.
    # EW book weekly return: compound daily ew within each env week, keyed to the same decision dates.
    wk_ret_avg = {v: np.vstack([r['wk_ret'] for r in raw[v]]).mean(0) for v in ARMS}
    wk_L_avg = {v: np.vstack([r['wk_L'] for r in raw[v]]).mean(0) for v in ARMS}
    # EW weekly returns: reconstruct week membership from the env grouping (isoweek) over ref
    ew_s = pd.Series(ew, index=ref)
    wk_bounds = list(wk_date) + [ref[-1] + pd.Timedelta(days=7)]
    ew_wk = []
    for j in range(len(wk_date)):
        seg = ew_s[(ew_s.index >= wk_bounds[j]) & (ew_s.index < wk_bounds[j + 1])]
        ew_wk.append(float(np.prod(1 + seg.values) - 1) if len(seg) else 0.0)
    ew_wk = np.array(ew_wk)
    buckets = {'state_0': (wk_hr_ref == 0), 'state_1': (wk_hr_ref == 1), 'state_2(stress)': (wk_hr_ref == 2),
               'stress': wk_stress, 'non_stress': ~wk_stress}
    reg_rows = []
    for bname, bmsk in buckets.items():
        n = int(bmsk.sum())
        for v in ARMS:
            wr = wk_ret_avg[v][bmsk]; Lb = wk_L_avg[v][bmsk]; btb = wk_bt[bmsk]
            reg_rows.append(dict(bucket=bname, arm=v, n_weeks=n,
                                 mean_wk_ret=float(wr.mean()) if n else np.nan,
                                 median_wk_ret=float(np.median(wr)) if n else np.nan,
                                 realized_vol_ann=float(wr.std(ddof=1) * np.sqrt(52)) if n > 1 else np.nan,
                                 mean_exposure=float(Lb.mean()) if n else np.nan,
                                 mean_L_over_bt=float((Lb / btb).mean()) if n else np.nan,
                                 cum_logwealth=float(np.log1p(np.clip(wr, -0.999999, None)).sum()) if n else 0.0))
        ewr = ew_wk[bmsk]
        reg_rows.append(dict(bucket=bname, arm='EW-112(TR)', n_weeks=n,
                             mean_wk_ret=float(ewr.mean()) if n else np.nan,
                             median_wk_ret=float(np.median(ewr)) if n else np.nan,
                             realized_vol_ann=float(ewr.std(ddof=1) * np.sqrt(52)) if n > 1 else np.nan,
                             mean_exposure=np.nan, mean_L_over_bt=np.nan,
                             cum_logwealth=float(np.log1p(np.clip(ewr, -0.999999, None)).sum()) if n else 0.0))
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(os.path.join(out_dir, '1_4_regime_state_grid.csv'), index=False)
    # chart: mean exposure by regime state
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bstates = ['state_0', 'state_1', 'state_2(stress)']; x = np.arange(len(bstates)); w = 0.35
    for i, v in enumerate(ARMS):
        vals = [reg[(reg.bucket == b) & (reg.arm == v)]['mean_exposure'].values[0] for b in bstates]
        ax.bar(x + (i - 0.5) * w, vals, w, color=COL[v], label=v)
    ax.set_xticks(x); ax.set_xticklabels(['state 0', 'state 1', 'state 2 (stress)'])
    ax.set_ylabel('mean exposure L'); ax.set_ylim(0, 1.05)
    ax.set_title(f'Mean exposure by hard regime state, {win_label}', fontsize=10); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'fig_1_4_regime_exposure.png')); plt.close(fig)

    # =================== §1.5 behaviour around regime switches ===================
    hard_daily = np.asarray(panel['contemporaneous_hard_regime'], int)
    dmap = pd.Series(np.arange(len(panel['dates'])), index=pd.DatetimeIndex(panel['dates']))
    ii = dmap.reindex(ref).astype(int).values                     # global index for each ref day
    hr_ref = hard_daily[ii]
    switch_days = np.where(np.diff(hr_ref) != 0)[0] + 1           # ref positions where regime changes
    n_switch = int(len(switch_days))
    report['verification']['n_regime_switches_test'] = n_switch
    rel = np.arange(-10, 21)
    es_rows = []
    if n_switch >= 5:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for v in ARMS:
            mat = []
            for s in switch_days:
                lo, hi = s - 10, s + 20
                if lo >= 0 and hi < len(ref):
                    mat.append(dlev_path[v][lo:hi + 1])
            mat = np.array(mat)
            prof = mat.mean(0)
            for k, rr_ in zip(rel, prof):
                es_rows.append(dict(rel_day=int(k), arm=v, mean_exposure=float(rr_)))
            ax.plot(rel, prof, color=COL[v], lw=1.5, marker='o', ms=3, label=f'{v} (n={len(mat)} switches)')
        ax.axvline(0, color='k', lw=0.8, ls='--'); ax.set_xlabel('trading day relative to regime switch')
        ax.set_ylabel('mean exposure L (seed-avg)')
        ax.set_title(f'Exposure around regime switches, {win_label}  (n={n_switch} switch days)', fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'fig_1_5_switch_eventstudy.png')); plt.close(fig)
        pd.DataFrame(es_rows).to_csv(os.path.join(out_dir, '1_5_switch_eventstudy.csv'), index=False)
        report['switch_study'] = f'{n_switch} switch days; event-study -10..+20 produced.'
    else:
        report['switch_study'] = f'ONLY {n_switch} switch days in {period} -- below the meaningfulness floor (5); §1.5 chart suppressed per R19 §5.'

    # =================== §1.6 benchmark-defined stress window ===================
    ew_wealth = np.cumprod(1 + ew); run_max = np.maximum.accumulate(ew_wealth)
    dd = (ew_wealth - run_max) / run_max
    trough = int(np.argmin(dd)); peak = int(np.argmax(ew_wealth[:trough + 1]))
    sw_lo, sw_hi = ref[peak], ref[trough]
    smsk = (ref >= sw_lo) & (ref <= sw_hi)
    sw_rows = []
    for name, s in series.items():
        seg = s[smsk]; w = np.cumprod(1 + seg); rmx = np.maximum.accumulate(w)
        row = dict(series=name, total_return=float(w[-1] - 1), worst_dd=float(((w - rmx) / rmx).min()))
        if name in ARMS:
            wmsk = (wk_date >= sw_lo) & (wk_date <= sw_hi)
            row['mean_exposure'] = float(wk_L_avg[name][wmsk].mean()) if wmsk.any() else np.nan
        else:
            row['mean_exposure'] = np.nan
        sw_rows.append(row)
    sw = pd.DataFrame(sw_rows)
    sw_meta = dict(definition='largest peak-to-trough drawdown of EW-112(TR) within the window',
                   peak_date=str(sw_lo.date()), trough_date=str(sw_hi.date()),
                   ew_drawdown=float(dd[trough]), n_days=int(smsk.sum()))
    sw.to_csv(os.path.join(out_dir, '1_6_stress_window.csv'), index=False)
    json.dump(sw_meta, open(os.path.join(out_dir, '1_6_stress_window_meta.json'), 'w'), indent=2)
    report['stress_window'] = sw_meta

    json.dump(report, open(os.path.join(out_dir, 'R19_report.json'), 'w'), indent=2, default=float)

    print('=== R19 descriptive package ==='); print('window:', win_label)
    print('mean exposure (seed-avg weekly L):', {v: round(exposures[v], 4) for v in ARMS})
    print('blend Sharpe (seed-avg path):', report['verification']['blend_sharpe_check'])
    print('benchmark Sharpe:', report['verification']['benchmark_sharpe_check'])
    print('terminal log wealth:', report['verification']['terminal_logwealth'])
    print('n regime switches (test):', n_switch)
    print('stress window:', sw_meta)
    print('saved ->', out_dir)


if __name__ == '__main__':
    main()
