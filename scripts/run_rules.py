#!/usr/bin/env python
"""DESIGN_V6_SLV1 §8 (checkpoint #1) -- rules-first val readout through SleevePortfolioEnv, under
BOTH engines (studentt_K3+macro primary, gauss_K3+macro runner-up). Full rule set (6 core +
leverage-matched Soft/HardRegimeVolTarget + 5d-EMA smoothed-hard control) + EW-112 & ^OEX-TR
benchmarks, with soft-hard Sharpe-diff (HAC Jobson-Korkie + stationary block-bootstrap CI) and the
cross-engine sign-consistency check. Zero-RL, VAL ONLY.

Run: python scripts/run_rules.py [--period val]
Outputs -> outputs/eval_v6/rules_first/ (E1 per engine + contrasts json) + Desktop report."""
import os, sys, json, argparse
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)

from src.config import VAL_START, VAL_END
from src.stats import perf_metrics, sharpe_diff_test, stationary_bootstrap_ci
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_rules import sleeve_rules_extended

ENGINES = {'slv1': 'studentt_K3+macro', 'gauss': 'gauss_K3+macro'}
OUT = os.path.join(ROOT, 'outputs', 'eval_v6', 'rules_first'); os.makedirs(OUT, exist_ok=True)
METRICS = ['CAGR', 'Vol', 'Sharpe', 'Sortino', 'MaxDD', 'CVaR', 'Calmar', 'DDduration']


def align(returns, dates, ref_idx):
    return pd.Series(np.asarray(returns, float), index=pd.DatetimeIndex(dates)).reindex(ref_idx).fillna(0.0).values


def sr_diff(a):
    f = lambda x: x.mean() / (x.std() + 1e-12)
    return f(a[:, 0]) - f(a[:, 1])


def benchmarks(panel, ref_idx, period):
    idx = panel[f'{period}_idx']; idx = idx[idx >= panel['valid_start_idx']]
    r = np.expm1(panel['daily_returns'][idx]); av = panel['availability'][idx]
    ew = pd.Series((r * av).sum(1) / np.clip(av.sum(1), 1, None),
                   index=pd.DatetimeIndex(panel['dates'][idx])).reindex(ref_idx).fillna(0.0).values
    out = {'EW-112(TR)': ew}
    tr = pd.read_csv('outputs/benchmark_oex_tr.csv', index_col=0, parse_dates=True).iloc[:, 0]
    out['^OEX(TR)'] = tr.reindex(ref_idx).pct_change().fillna(0.0).values
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--period', default='val'); args = ap.parse_args()
    period = args.period
    per_engine_tables = {}; contrasts = {}

    for tag, label in ENGINES.items():
        print(f'\n===== engine {tag} ({label}) =====')
        panel = build_sleeve_panel(engine_tag=tag)
        paths, calib = sleeve_rules_extended(panel, period)
        ref = pd.DatetimeIndex(sorted(set(paths['FixedKelly']['dates'])))   # full-val reference index
        aligned = {name: align(p['returns'], p['dates'], ref) for name, p in paths.items()}
        aligned.update(benchmarks(panel, ref, period))

        rows = {}
        for name, r in aligned.items():
            m = {k: perf_metrics(r)[k] for k in METRICS}
            if name in paths:
                m['MeanExposure'] = float(np.mean(paths[name]['leverage']))
                m['Ruined'] = paths[name]['ruined']; m['Freezes'] = paths[name]['n_freezes']
            else:
                m['MeanExposure'] = np.nan; m['Ruined'] = ''; m['Freezes'] = ''
            rows[name] = m
        tbl = pd.DataFrame(rows).T
        tbl.to_csv(os.path.join(OUT, f'E1_rules_{tag}.csv'))
        per_engine_tables[tag] = tbl
        print(tbl[METRICS + ['MeanExposure', 'Ruined']].round(3).to_string())

        # --- soft-hard contrasts (HAC + block-bootstrap CI), aligned daily paths ---
        pairs = {
            'SoftVT-HardVT': ('SoftRegimeVolTarget', 'HardRegimeVolTarget'),
            'SoftVT-HardVT_matched': ('SoftRegimeVolTarget_LM', 'HardRegimeVolTarget_LM'),
            'SoftKelly-HardKelly': ('SoftRegimeKelly', 'HardRegimeKelly'),
            'SoftVT-SmoothedHard': ('SoftRegimeVolTarget', 'SmoothedHardVolTarget'),
        }
        eng_contr = {}
        for cname, (a, b) in pairs.items():
            ra, rb = aligned[a], aligned[b]
            hac = sharpe_diff_test(ra, rb)
            ci = stationary_bootstrap_ci(np.column_stack([ra, rb]), sr_diff, mean_block=20, B=2000)
            eng_contr[cname] = dict(sr_soft=round(hac['sr_a'] * np.sqrt(252), 3),
                                    sr_hard=round(hac['sr_b'] * np.sqrt(252), 3),
                                    delta_ann=round((hac['sr_a'] - hac['sr_b']) * np.sqrt(252), 3),
                                    tstat=round(hac['tstat'], 2), pvalue=round(hac['pvalue'], 4),
                                    boot_ci=[round(ci['lo'] * np.sqrt(252), 3), round(ci['hi'] * np.sqrt(252), 3)])
        contrasts[tag] = eng_contr
        print('\nsoft-hard contrasts (annualized Sharpe diff, HAC p + block-boot CI):')
        for cn, d in eng_contr.items():
            print(f"  {cn:22s} soft {d['sr_soft']:+.2f} - hard {d['sr_hard']:+.2f} = {d['delta_ann']:+.3f} "
                  f"(p={d['pvalue']}, CI {d['boot_ci']})")

    # --- cross-engine sign consistency of the matched soft-hard contrast (§8 ii) ---
    d_slv1 = contrasts['slv1']['SoftVT-HardVT_matched']['delta_ann']
    d_gauss = contrasts['gauss']['SoftVT-HardVT_matched']['delta_ann']
    sign_consistent = (np.sign(d_slv1) == np.sign(d_gauss))
    contrasts['cross_engine'] = dict(matched_soft_hard_slv1=d_slv1, matched_soft_hard_gauss=d_gauss,
                                     sign_consistent=bool(sign_consistent))
    json.dump(contrasts, open(os.path.join(OUT, 'soft_hard_contrasts.json'), 'w'), indent=2, default=float)
    print(f'\ncross-engine matched soft-hard sign-consistent: {sign_consistent} '
          f'(slv1 {d_slv1:+.3f}, gauss {d_gauss:+.3f})')
    print(f'\nsaved -> {OUT}')
    return per_engine_tables, contrasts


if __name__ == '__main__':
    main()
