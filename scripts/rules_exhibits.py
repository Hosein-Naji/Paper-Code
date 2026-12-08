#!/usr/bin/env python
"""DESIGN_V6_SLV1 Task 4 -- two rules-first exhibits (weekly cadence, val, zero-RL).
(a) sub-period decomposition of the §8 table (Q4-2018 / COVID / residual-val, both engines): does the
    regime family win the crash and give it back in the V-recovery?
(b) leverage-path event study, Soft/HardRegimeVolTarget vs VolTarget, +-10 td around the COVID stress
    ENTRY and EXIT: L_t, running drawdown, and the sigma_mix vs sigma_argmax trace (mixture geometry).
Outputs -> outputs/eval_v6/exhibits/."""
import os, sys, json
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.stats import perf_metrics
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_rules import run_sleeve_rule, sleeve_calibration
from src.baselines import vol_target_leverage, regime_voltarget_hard, regime_voltarget_soft

OUT = os.path.join(ROOT, 'outputs', 'eval_v6', 'exhibits'); os.makedirs(OUT, exist_ok=True)
SUBPERIODS = {'Q4_2018': ('2018-09-21', '2019-02-28'), 'COVID': ('2020-02-19', '2020-06-30')}


def rule_fns(panel):
    c = sleeve_calibration(panel)
    return {
        'VolTarget': lambda p, i: vol_target_leverage(float(p['book_vol21'][i]), c['sigma_star']),
        'HardRegimeVolTarget': lambda p, i: regime_voltarget_hard(int(p['slv1_hard_fc'][i]), c['vol_table'], c['sigma_star']),
        'SoftRegimeVolTarget': lambda p, i: regime_voltarget_soft(p['slv1_soft_fc'][i], c['vol_table'], c['sigma_star']),
    }


def subperiod_metrics(returns, dates, lo, hi):
    s = pd.Series(returns, index=pd.DatetimeIndex(dates)); r = s[(s.index >= lo) & (s.index <= hi)].values
    if len(r) < 3:
        return dict(total_ret=np.nan, Sharpe=np.nan, MaxDD=np.nan, CVaR=np.nan, n=len(r))
    m = perf_metrics(r)
    return dict(total_ret=float(np.prod(1 + r) - 1), Sharpe=m['Sharpe'], MaxDD=m['MaxDD'], CVaR=m['CVaR'], n=len(r))


def main():
    # ---- (a) sub-period decomposition, both engines ----
    rows = {}
    for tag in ('slv1', 'gauss'):
        panel = build_sleeve_panel(engine_tag=tag)
        fns = rule_fns(panel)
        # EW-112 book on val
        idx = panel['val_idx']; idx = idx[idx >= panel['valid_start_idx']]
        ewr = ((np.expm1(panel['daily_returns'][idx]) * panel['availability'][idx]).sum(1)
               / np.clip(panel['availability'][idx].sum(1), 1, None))
        ewd = pd.DatetimeIndex(panel['dates'][idx])
        series = {'EW-112(TR)': (ewr, ewd)}
        for name, fn in fns.items():
            r = run_sleeve_rule(panel, fn, 'val', decision_freq='weekly')
            series[name] = (r['returns'], r['dates'])
        for name, (ret, dts) in series.items():
            s = pd.Series(ret, index=pd.DatetimeIndex(dts))
            used = pd.Series(False, index=s.index)
            for wn, (lo, hi) in SUBPERIODS.items():
                m = subperiod_metrics(ret, dts, lo, hi)
                rows[f'{tag}|{name}|{wn}'] = m
                used |= (s.index >= lo) & (s.index <= hi)
            resid = s[~used].values
            rows[f'{tag}|{name}|residual'] = dict(total_ret=float(np.prod(1 + resid) - 1),
                                                  Sharpe=perf_metrics(resid)['Sharpe'],
                                                  MaxDD=perf_metrics(resid)['MaxDD'],
                                                  CVaR=perf_metrics(resid)['CVaR'], n=len(resid))
    A = pd.DataFrame(rows).T; A.to_csv(os.path.join(OUT, 'subperiod_decomposition.csv'))
    print('=== (a) SUB-PERIOD DECOMPOSITION (total return / Sharpe / MaxDD) ===')
    for tag in ('slv1', 'gauss'):
        print(f'  [engine {tag}]')
        for name in ('EW-112(TR)', 'VolTarget', 'HardRegimeVolTarget', 'SoftRegimeVolTarget'):
            cells = ' | '.join(f'{wn}: ret {A.loc[f"{tag}|{name}|{wn}"].total_ret:+.1%} S {A.loc[f"{tag}|{name}|{wn}"].Sharpe:+.2f} DD {A.loc[f"{tag}|{name}|{wn}"].MaxDD:+.1%}'
                               for wn in ('Q4_2018', 'COVID', 'residual'))
            print(f'    {name:20s} {cells}')

    # ---- (b) leverage-path event study around COVID entry/exit (slv1) ----
    panel = build_sleeve_panel(engine_tag='slv1')
    canon = pd.read_csv('outputs/regime_primary_daily_slv1.csv', index_col=0, parse_dates=True)
    covid = canon.loc['2020-01-15':'2020-06-30', 'hard_label']
    entry = covid[covid == 2].index[0]
    post = canon.loc[entry:'2020-12-31', 'hard_label']       # stress can persist for months -> widen
    exits = post[post < 2]
    exit_ = exits.index[0] if len(exits) else None
    events = [('entry', entry)] + ([('exit', exit_)] if exit_ is not None else [])
    print(f'  (stress ENTRY {entry.date()}, EXIT {exit_.date() if exit_ is not None else "none by 2020-12-31 (stress persisted)"})')
    grid = pd.DatetimeIndex(panel['dates'])
    def win(center):
        pos = grid.searchsorted(center); return grid[max(0, pos - 10)], grid[min(len(grid) - 1, pos + 10)]
    fns = rule_fns(panel)
    lev_paths = {}
    for name, fn in fns.items():
        r = run_sleeve_rule(panel, fn, 'val', decision_freq='weekly')
        lev_paths[name] = pd.Series(r['day_leverage'], index=pd.DatetimeIndex(r['dates']))
    sig = pd.DataFrame({'sigma_mix': panel['slv1_sigma_mix'], 'sigma_argmax': panel['slv1_sigma_argmax']},
                       index=grid)
    ev_rows = []
    for label, center in events:
        lo, hi = win(center)
        wdates = grid[(grid >= lo) & (grid <= hi)]
        for d in wdates:
            row = dict(event=label, center=str(center.date()), date=str(d.date()),
                       offset_td=int(grid.searchsorted(d) - grid.searchsorted(center)),
                       sigma_mix=float(sig.loc[d, 'sigma_mix']), sigma_argmax=float(sig.loc[d, 'sigma_argmax']))
            for name in fns:
                row[f'L_{name}'] = float(lev_paths[name].get(d, np.nan))
            ev_rows.append(row)
    E = pd.DataFrame(ev_rows); E.to_csv(os.path.join(OUT, 'covid_leverage_event_study.csv'), index=False)
    print(f'\n=== (b) COVID stress leverage at offsets -5,0,+5,+10 (entry, and exit if any) ===')
    for label, _c in events:
        sub = E[E.event == label]
        for off in (-5, 0, 5, 10):
            r = sub[sub.offset_td == off]
            if len(r):
                r = r.iloc[0]
                print(f'  {label} t{off:+d} ({r.date}): L_soft {r.L_SoftRegimeVolTarget:.2f} L_hard {r.L_HardRegimeVolTarget:.2f} '
                      f'L_vt {r.L_VolTarget:.2f} | sigma_mix {r.sigma_mix:.4f} sigma_argmax {r.sigma_argmax:.4f}')
    # mixture-geometry summary: soft-minus-hard leverage at entry vs exit windows
    e = E[E.event == 'entry']; x = E[E.event == 'exit']
    smh_exit = (float((x.L_SoftRegimeVolTarget - x.L_HardRegimeVolTarget).mean()) if len(x) else None)
    summ = dict(entry=entry.date().isoformat(), exit=(exit_.date().isoformat() if exit_ is not None else None),
                soft_minus_hard_L_entry_mean=float((e.L_SoftRegimeVolTarget - e.L_HardRegimeVolTarget).mean()),
                soft_minus_hard_L_exit_mean=smh_exit)
    json.dump(summ, open(os.path.join(OUT, 'mixture_geometry_summary.json'), 'w'), indent=2, default=float)
    print(f"\n  mixture geometry: soft-hard mean L at ENTRY window {summ['soft_minus_hard_L_entry_mean']:+.3f}"
          + (f", at EXIT window {smh_exit:+.3f}" if smh_exit is not None else " (no stress exit in-window)"))
    print(f'\nsaved -> {OUT}')


if __name__ == '__main__':
    main()
