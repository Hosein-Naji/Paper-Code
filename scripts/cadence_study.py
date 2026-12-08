#!/usr/bin/env python
"""DESIGN_V6_SLV1 §5.3 (Task 2) -- cadence counterfactual event study, RULE-LEVEL, ZERO RL, VAL ONLY.

Runs the 6 §8 rules under WEEKLY (as built) and DAILY cadence through SleevePortfolioEnv on val;
reports full-val + Q4-2018/COVID stress-window (peak-to-trough +-10 td) tail metrics, then applies
the PRE-COMMITTED decision rule.

MATERIALITY CRITERION (fixed here, not re-litigated): the §5.3 fallback FIRES iff, averaged over the
two regime vol-target rules (Soft/HardRegimeVolTarget) and the two stress windows, DAILY cadence
reduces the window MaxDD magnitude by >= 20% relative to weekly AND does not worsen the window CVaR5.
Outputs -> outputs/eval_v6/cadence/."""
import os, sys, json
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.config import VAL_END
from src.stats import perf_metrics
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_rules import run_sleeve_rule, sleeve_calibration
from src.baselines import (vol_target_leverage, soft_regime_kelly_leverage,
                           regime_voltarget_hard, regime_voltarget_soft)

OUT = os.path.join(ROOT, 'outputs', 'eval_v6', 'cadence'); os.makedirs(OUT, exist_ok=True)
REGIME_VT = ['HardRegimeVolTarget', 'SoftRegimeVolTarget']   # the rules the decision rule watches


def window_metrics(returns, dates, lev, dts_grid, lo, hi):
    """MaxDD, CVaR5, mean exposure over the [lo,hi] window of a daily path."""
    s = pd.Series(returns, index=pd.DatetimeIndex(dates))
    m = (s.index >= lo) & (s.index <= hi)
    r = s[m].values
    if len(r) < 3:
        return dict(win_MaxDD=np.nan, win_CVaR5=np.nan, win_meanExp=np.nan, n=int(len(r)))
    w = np.cumprod(1 + r); dd = float(((w - np.maximum.accumulate(w)) / np.maximum.accumulate(w)).min())
    nt = max(1, int(np.ceil(0.05 * len(r))))
    cvar = float(np.sort(r)[:nt].mean())
    lp = pd.Series(lev, index=pd.DatetimeIndex(dates))[m].values
    return dict(win_MaxDD=dd, win_CVaR5=cvar, win_meanExp=float(np.mean(lp)), n=int(len(r)))


def main():
    panel = build_sleeve_panel(engine_tag='slv1')
    c = sleeve_calibration(panel)
    rules = {
        'FixedKelly': lambda p, i: c['L_fixed'],
        'VolTarget': lambda p, i: vol_target_leverage(float(p['book_vol21'][i]), c['sigma_star']),
        'HardRegimeKelly': lambda p, i: c['kelly_table'][int(p['slv1_hard_fc'][i])],
        'SoftRegimeKelly': lambda p, i: soft_regime_kelly_leverage(p['slv1_soft_fc'][i], c['kelly_moments']),
        'HardRegimeVolTarget': lambda p, i: regime_voltarget_hard(int(p['slv1_hard_fc'][i]), c['vol_table'], c['sigma_star']),
        'SoftRegimeVolTarget': lambda p, i: regime_voltarget_soft(p['slv1_soft_fc'][i], c['vol_table'], c['sigma_star']),
    }
    # stress windows (book peak->trough +-10 td), both inside val
    grid = pd.DatetimeIndex(panel['dates'])
    def pad(d, k):
        pos = grid.searchsorted(pd.Timestamp(d)); return grid[max(0, pos + k)]
    WINDOWS = {'Q4_2018': (pad('2018-09-21', -10), pad('2018-12-24', 10)),
               'COVID':   (pad('2020-02-19', -10), pad('2020-03-23', 10))}

    full_rows, win_rows = {}, {}
    for cad in ('weekly', 'daily'):
        for name, fn in rules.items():
            r = run_sleeve_rule(panel, fn, 'val', decision_freq=cad)
            key = f'{name}|{cad}'
            m = {k: perf_metrics(r['returns'])[k] for k in ['Sharpe', 'MaxDD', 'CVaR', 'Calmar', 'Sortino']}
            m['ruined'] = r['ruined']; m['mean_turnover_per_step'] = float(np.nan)
            full_rows[key] = m
            for wn, (lo, hi) in WINDOWS.items():
                win_rows[f'{name}|{cad}|{wn}'] = window_metrics(r['returns'], r['dates'],
                                                                r['day_leverage'], grid, lo, hi)

    full = pd.DataFrame(full_rows).T; win = pd.DataFrame(win_rows).T
    full.to_csv(os.path.join(OUT, 'cadence_full_val.csv')); win.to_csv(os.path.join(OUT, 'cadence_stress_windows.csv'))

    print('=== FULL-VAL (Sharpe / MaxDD / CVaR5 / Calmar), weekly vs daily ===')
    for name in rules:
        w_, d_ = full.loc[f'{name}|weekly'], full.loc[f'{name}|daily']
        print(f'  {name:22s} weekly S={w_.Sharpe:+.3f} DD={w_.MaxDD:+.3f} CVaR={w_.CVaR:+.4f} | '
              f'daily S={d_.Sharpe:+.3f} DD={d_.MaxDD:+.3f} CVaR={d_.CVaR:+.4f}')
    print('\n=== STRESS-WINDOW MaxDD (peak->trough +-10td), weekly vs daily ===')
    for wn in WINDOWS:
        print(f'  [{wn}]')
        for name in rules:
            w_ = win.loc[f'{name}|weekly|{wn}']; d_ = win.loc[f'{name}|daily|{wn}']
            print(f'    {name:22s} weekly MaxDD={w_.win_MaxDD:+.3f} CVaR={w_.win_CVaR5:+.4f} exp={w_.win_meanExp:.2f} | '
                  f'daily MaxDD={d_.win_MaxDD:+.3f} CVaR={d_.win_CVaR5:+.4f} exp={d_.win_meanExp:.2f}')

    # ---- PRE-COMMITTED DECISION RULE ----
    ddw = np.mean([abs(win.loc[f'{r}|weekly|{wn}'].win_MaxDD) for r in REGIME_VT for wn in WINDOWS])
    ddd = np.mean([abs(win.loc[f'{r}|daily|{wn}'].win_MaxDD) for r in REGIME_VT for wn in WINDOWS])
    cvw = np.mean([win.loc[f'{r}|weekly|{wn}'].win_CVaR5 for r in REGIME_VT for wn in WINDOWS])
    cvd = np.mean([win.loc[f'{r}|daily|{wn}'].win_CVaR5 for r in REGIME_VT for wn in WINDOWS])
    dd_improve = (ddw - ddd) / max(ddw, 1e-9)      # relative reduction in |MaxDD|
    cvar_not_worse = cvd >= cvw - 1e-6             # CVaR5 (a negative number) not more negative
    fires = (dd_improve >= 0.20) and cvar_not_worse
    decision = dict(regime_vt_rules=REGIME_VT, criterion='avg |win MaxDD| reduced >=20% AND CVaR5 not worse',
                    weekly_avg_win_MaxDD=float(ddw), daily_avg_win_MaxDD=float(ddd),
                    relative_MaxDD_improvement=float(dd_improve),
                    weekly_avg_win_CVaR5=float(cvw), daily_avg_win_CVaR5=float(cvd),
                    cvar_not_worse=bool(cvar_not_worse), FALLBACK_FIRES=bool(fires))
    json.dump(decision, open(os.path.join(OUT, 'cadence_decision.json'), 'w'), indent=2, default=float)
    print('\n=== §5.3 DECISION ===')
    print(f'  regime-VT avg |win MaxDD|: weekly {ddw:.3f} -> daily {ddd:.3f}  ({dd_improve:+.1%} relative)')
    print(f'  regime-VT avg win CVaR5:   weekly {cvw:.4f} -> daily {cvd:.4f}  (not worse: {cvar_not_worse})')
    print(f'  FALLBACK FIRES: {fires}  (criterion: >=20% |MaxDD| reduction AND CVaR5 not worse)')
    print(f'\nsaved -> {OUT}')
    return decision


if __name__ == '__main__':
    main()
