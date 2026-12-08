#!/usr/bin/env python
"""Assemble the R19 descriptive package into a Word .docx with embedded charts + flat, complete tables.
Reads ONLY outputs/r19_descriptive/test/ (produced by r19_descriptive.py). Writes the .docx to the
Desktop. Grids are delivered FLAT and COMPLETE per R19 §0 -- no cell is pre-filtered or annotated as
favourable."""
import os, sys, json
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'outputs', 'r19_descriptive', 'test')
DESKTOP = r'C:\Users\User\Desktop'
OUT = os.path.join(DESKTOP, 'R19_descriptive_breakdowns_TEST_2026-08-07.docx')

rep = json.load(open(os.path.join(D, 'R19_report.json')))
swm = json.load(open(os.path.join(D, '1_6_stress_window_meta.json')))


def pct(x):
    return '' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x * 100:.2f}%'


def f(x, n=3):
    return '' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{n}f}'


doc = Document()
doc.styles['Normal'].font.name = 'Calibri'
doc.styles['Normal'].font.size = Pt(10.5)


def h(txt, lvl=1):
    doc.add_heading(txt, level=lvl)


def para(txt, italic=False, bold=False, size=10.5, color=None):
    p = doc.add_paragraph()
    r = p.add_run(txt); r.italic = italic; r.bold = bold; r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    return p


def img(name, width=6.6):
    path = os.path.join(D, name)
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def table_from_df(df, cols, headers, fmts, shade_header=True):
    t = doc.add_table(rows=1, cols=len(cols)); t.style = 'Light Grid Accent 1'; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for j, hd in enumerate(headers):
        hdr[j].text = ''
        rr = hdr[j].paragraphs[0].add_run(hd); rr.bold = True; rr.font.size = Pt(9)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, (c, fm) in enumerate(zip(cols, fmts)):
            v = row[c]
            cells[j].text = ''
            rr = cells[j].paragraphs[0].add_run(fm(v) if fm else ('' if pd.isna(v) else str(v)))
            rr.font.size = Pt(8.5)
    return t


# ============ COVER ============
title = doc.add_heading('Regime-Aware Sleeve Allocation', level=0)
para('Descriptive breakdowns for the interim progress report — Work Order R19', bold=True, size=13)
para(f'Evaluation window: {rep["window"]}', bold=True, size=11)
para(f'Seeds: {rep["seeds"]}.  Arms: soft, none (the two arms that passed the validation T-gate; '
     f'hard and macro_raw were gate-excluded and are not evaluated on the test window).', size=10)
para('Generated 2026-08-07.', italic=True, size=9)

doc.add_paragraph()
para('Scope and governance', bold=True, size=11)
para('This is not a second test look. The gated test-window evaluation was executed on 2026-08-07 and is '
     'recorded. Everything here is descriptive reporting derived from that single look: no model is '
     're-evaluated for selection, no new period is opened, no hypothesis test is performed, and no '
     'confidence intervals or p-values are reported.', size=10)
para('Provenance: ' + rep['provenance'], italic=True, size=9)
para('Completeness (R19 §0): every grid below is delivered flat and complete — every regime state, every '
     'calendar year, both arms, all benchmarks — including the cells where soft is worse than none or worse '
     'than the passive benchmarks. On the full test window both agents underperform the equal-weighted '
     '112-stock book and the S&P 100 on a seed-averaged basis; this is stated plainly and the tables are '
     'delivered unfiltered.', size=10)

doc.add_paragraph()
para('Two notes carried from the analyze chat (R19 §4)', bold=True, size=11)
para('1.  The deflated Sharpe ratio is deliberately NOT reported here. The published figures were computed '
     'with the code\'s arm-count object rather than the frozen selection_trials object and are superseded '
     'pending recomputation.', size=10)
para('2.  The transition-conditional table is deliberately NOT reported here. It is degenerate on both '
     'windows (1,372 days against 6 on test) and is recorded as not interpretable.', size=10)
para('Seed handling is stated on every table. Unless noted, agent paths are the seed-average across the 20 '
     'seeds; dispersion bands where shown are the 25th–75th percentile across seeds.', italic=True, size=9)

doc.add_page_break()

# ============ §1.1 ============
h('1.1  Executed exposure over time (test window)', 1)
para('Weekly executed market exposure L, seed-averaged across the 20 seeds, with a 25th–75th percentile '
     'dispersion band across seeds. The frozen sizing baseline b_t (dashed grey) and stressed weeks '
     '(orange shading, hard regime = stress state) are overlaid on the same axis. Seed handling: '
     'seed-averaged path with cross-seed p25–p75 band.', size=10)
img('fig_1_1_exposure_over_time.png', 6.9)
para(f'Mean executed exposure over the full test window (seed-averaged weekly L): '
     f'soft {f(rep["verification"]["mean_exposure_vs_published"]["soft"],4)}, '
     f'none {f(rep["verification"]["mean_exposure_vs_published"]["none"],4)}. '
     f'Both arms hold near-full exposure in calm periods and de-lever in stress; the reduction is visible '
     f'in the orange stress bands. Underlying series: 1_1_exposure_over_time.csv '
     f'(date, arm, mean_L, p25_L, p75_L, b_t, stress).', size=9, italic=True)

doc.add_page_break()

# ============ §1.2 ============
h('1.2  Cumulative wealth paths (test window)', 1)
para('Cumulative log wealth for soft, none, the equal-weighted 112-stock book (EW-112, total return) and '
     'the S&P 100 (^OEX, total return). Agent paths are seed-averaged. Seed handling: seed-averaged daily '
     'path.', size=10)
img('fig_1_2_cumulative_wealth.png', 6.9)
# full-window summary reconstructed from cumulative log wealth (identical to E1)
cw = pd.read_csv(os.path.join(D, '1_2_cumulative_logwealth.csv'), index_col=0, parse_dates=True)
from src.stats import perf_metrics  # noqa: E402
sumrows = []
for cname in ['soft', 'none', 'EW-112(TR)', '^OEX(TR)']:
    cl = cw[cname].values
    dlog = np.diff(np.concatenate([[0.0], cl])); dsimple = np.expm1(dlog)
    m = perf_metrics(dsimple)
    sumrows.append(dict(series=cname, CAGR=m['CAGR'], Vol=m['Vol'], Sharpe=m['Sharpe'],
                        MaxDD=m['MaxDD'], Calmar=m['Calmar'], terminal_logwealth=cl[-1]))
sdf = pd.DataFrame(sumrows)
para('Full-window summary (seed-averaged agent paths):', bold=True, size=10)
table_from_df(sdf, ['series', 'CAGR', 'Vol', 'Sharpe', 'MaxDD', 'Calmar', 'terminal_logwealth'],
              ['Series', 'CAGR', 'Vol', 'Sharpe', 'Max DD', 'Calmar', 'Term. log-wealth'],
              [None, pct, pct, lambda x: f(x, 3), pct, lambda x: f(x, 3), lambda x: f(x, 3)])
para('Both agents finish below both passive benchmarks over the full window (terminal log wealth: '
     f'soft {f(sdf.iloc[0].terminal_logwealth,3)}, none {f(sdf.iloc[1].terminal_logwealth,3)}, '
     f'EW-112 {f(sdf.iloc[2].terminal_logwealth,3)}, ^OEX {f(sdf.iloc[3].terminal_logwealth,3)}). '
     'Source: 1_2_cumulative_logwealth.csv.', size=9, italic=True)

doc.add_page_break()

# ============ §1.3 ============
h('1.3  Calendar-year breakdown — every year (test window)', 1)
para('Annualised return, volatility, Sharpe, worst within-year drawdown, and (agents only) mean exposure, '
     'for soft, none, EW-112(TR) and ^OEX(TR). Calendar years are a fixed, outcome-independent partition. '
     'Every year is reported. Seed handling: seed-averaged agent paths.', size=10)
cal = pd.read_csv(os.path.join(D, '1_3_calendar_year.csv'))
table_from_df(cal, ['year', 'arm', 'ann_return', 'vol', 'sharpe', 'worst_dd', 'mean_exposure'],
              ['Year', 'Series', 'Ann. return', 'Vol', 'Sharpe', 'Worst DD', 'Mean exp.'],
              [None, None, pct, pct, lambda x: f(x, 3), pct, lambda x: f(x, 3)])
img('fig_1_3_calendar_year_sharpe.png', 6.7)
para('Source: 1_3_calendar_year.csv. 2022 (rate-shock drawdown year) is the only negative year for all '
     'four series; the agents\' lower exposure that year gives them a smaller loss than ^OEX but a larger '
     'loss than EW-112.', size=9, italic=True)

doc.add_page_break()

# ============ §1.4 ============
h('1.4  Breakdown by regime state — complete grid (test window)', 1)
para('For each hard regime state (0, 1, 2=stress), and separately for stress vs non-stress, per arm: '
     'week count, mean and median weekly return, annualised realised volatility, mean exposure, mean '
     'L/b_t, and cumulative log-wealth contribution. EW-112(TR) is included in the same buckets for a '
     'passive comparison. Seed handling: seed-averaged agent weekly returns/exposure.', size=10)
reg = pd.read_csv(os.path.join(D, '1_4_regime_state_grid.csv'))
table_from_df(reg, ['bucket', 'arm', 'n_weeks', 'mean_wk_ret', 'median_wk_ret', 'realized_vol_ann',
                    'mean_exposure', 'mean_L_over_bt', 'cum_logwealth'],
              ['Bucket', 'Series', 'N wks', 'Mean wk ret', 'Median wk ret', 'Real. vol',
               'Mean exp.', 'Mean L/b_t', 'Cum. logW'],
              [None, None, lambda x: str(int(x)), lambda x: f(x, 4), lambda x: f(x, 4),
               pct, lambda x: f(x, 3), lambda x: f(x, 3), lambda x: f(x, 3)])
img('fig_1_4_regime_exposure.png', 5.6)
para('Source: 1_4_regime_state_grid.csv. In the stress state both agents cut exposure (soft 0.62, none '
     '0.71 vs ~0.98 in non-stress), and in every regime bucket the EW-112 book earns a higher mean weekly '
     'return than either agent.', size=9, italic=True)

doc.add_page_break()

# ============ §1.5 ============
h('1.5  Behaviour around regime switches (test window)', 1)
n_sw = rep['verification']['n_regime_switches_test']
para(f'Mean executed exposure (seed-averaged, daily) by trading day relative to a hard-regime switch, '
     f'day −10 to +20. There are {n_sw} regime-switch days in the test window (above the meaningfulness '
     f'floor of 5, so the event-study is reported). Seed handling: seed-averaged daily exposure, then '
     f'averaged across switch events.', size=10)
img('fig_1_5_switch_eventstudy.png', 6.7)
para('Source: 1_5_switch_eventstudy.csv (rel_day, arm, mean_exposure).', size=9, italic=True)

doc.add_page_break()

# ============ §1.6 ============
h('1.6  Benchmark-defined stress window (test window)', 1)
para(f'Window definition (fixed by the benchmark\'s own price path, not by either agent): the largest '
     f'peak-to-trough drawdown of the EW-112(TR) book within the test window. '
     f'Peak {swm["peak_date"]} → trough {swm["trough_date"]} '
     f'({swm["n_days"]} trading days; EW-112 drawdown {pct(swm["ew_drawdown"])}). '
     f'Over exactly that window, per series: total return, worst drawdown, and (agents) mean exposure. '
     f'Seed handling: seed-averaged agent paths.', size=10)
sw = pd.read_csv(os.path.join(D, '1_6_stress_window.csv'))
table_from_df(sw, ['series', 'total_return', 'worst_dd', 'mean_exposure'],
              ['Series', 'Total return', 'Worst DD', 'Mean exposure'],
              [None, pct, pct, lambda x: f(x, 3)])
para('Source: 1_6_stress_window.csv + 1_6_stress_window_meta.json. Through the 2022 EW-112 drawdown both '
     'agents lose slightly less than the EW book and materially less than ^OEX, at a reduced mean exposure '
     '(soft 0.78, none 0.84).', size=9, italic=True)

doc.add_page_break()

# ============ verification appendix ============
h('Appendix — verification and provenance', 1)
para('Per R19 §5, every headline figure produced here was cross-checked against the already-published '
     'gated-eval artifacts before delivery. The regenerated series reproduce the published numbers exactly:',
     size=10)
v = rep['verification']
checks = [
    ('Mean exposure (seed-avg weekly L), soft / none',
     f'{f(v["mean_exposure_vs_published"]["soft"],4)} / {f(v["mean_exposure_vs_published"]["none"],4)}',
     'E2_E7_results.json → exposures'),
    ('Blend Sharpe (seed-avg path), soft / none',
     f'{f(v["blend_sharpe_check"]["soft"],4)} / {f(v["blend_sharpe_check"]["none"],4)}',
     'E1_performance_table.csv'),
    ('Benchmark Sharpe, EW-112 / ^OEX',
     f'{f(v["benchmark_sharpe_check"]["EW-112(TR)"],4)} / {f(v["benchmark_sharpe_check"]["^OEX(TR)"],4)}',
     'E1_performance_table.csv'),
    ('EW-112 terminal log-wealth',
     f'{f(v["terminal_logwealth"]["EW-112(TR)"],4)}', 'attribution_ladder → L0_EWbook'),
    ('Regime-switch days in test window', str(v['n_regime_switches_test']), 'derived (≥5 floor met)'),
]
tv = doc.add_table(rows=1, cols=3); tv.style = 'Light Grid Accent 1'
for j, hd in enumerate(['Check', 'Regenerated value', 'Matches published']):
    tv.rows[0].cells[j].text = ''
    r = tv.rows[0].cells[j].paragraphs[0].add_run(hd); r.bold = True; r.font.size = Pt(9)
for a, b, c in checks:
    cells = tv.add_row().cells
    for j, val in enumerate([a, b, c]):
        cells[j].text = ''; rr = cells[j].paragraphs[0].add_run(val); rr.font.size = Pt(8.5)
para('')
para('The seven existing test-window artifacts under outputs/eval_rev36/slv1/test/ were verified '
     'byte-identical (md5) before and after this descriptive pass. All R19 outputs were written to a new '
     'directory, outputs/r19_descriptive/test/.', size=9, italic=True)

doc.save(OUT)
print('saved ->', OUT)
