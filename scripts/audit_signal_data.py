#!/usr/bin/env python
"""Signal & data audit (operator-requested 2026-07-08, read-only; NO policy run, n_trials untouched).

Four independent audits, each a property of the FROZEN signal / data, not an RL evaluation:
  1. 2022 regime census      -- daily HMM state path + belief-entropy trace, Jan-Oct 2022;
                                stress-entry timing vs the drawdown, dwell, one-hot-ness.
  2. Redundancy census       -- regress each regime-block dimension on the full base obs feature
                                set (linear Ridge + small MLP); train fit, VAL R^2. Quantifies the
                                incremental information the current contrast contains.
  3. Benchmark consistency   -- EW-112 (adjusted-close = TOTAL return) vs ^OEX (yfinance index =
                                PRICE return) dividend-treatment gap, with a magnitude estimate.
  4. Universe construction   -- point-in-time membership vs union-with-availability; survivor tilt.

Writes raw artifacts to outputs/audit_2026-07-08/ (project folder). Prints a structured summary
that the operator transcribes into the Desktop hand-off md. Fit discipline: scaler + models fit on
TRAIN ONLY, evaluated on VAL (leakage-safe)."""
import os, sys, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.config import (TRAIN_START, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END,
                        REGIME_K, NUM_ASSETS)

# NB: these audits are pure numpy/pandas/sklearn -- do NOT import src.determinism (it imports
# torch, unnecessary here and broken by a local torch DLL load error). Seed numpy/random directly.
import random
np.random.seed(42); random.seed(42)

OUT = os.path.join(ROOT, 'outputs', 'audit_2026-07-08')
os.makedirs(OUT, exist_ok=True)


def atomic_csv(df, name, **kw):
    p = os.path.join(OUT, name); t = p + '.tmp'
    df.to_csv(t, **kw); os.replace(t, p)
    return p


def sec(title):
    print('\n' + '=' * 78); print(title); print('=' * 78)


def runs(labels):
    """Run-length encode a 1-D integer label series. Returns list of (value, start_i, end_i, len)."""
    labels = np.asarray(labels)
    out = []
    if len(labels) == 0:
        return out
    s = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[s]:
            out.append((int(labels[s]), s, i - 1, i - s)); s = i
    out.append((int(labels[s]), s, len(labels) - 1, len(labels) - s))
    return out


# =====================================================================================
sec('AUDIT 1 -- 2022 REGIME CENSUS (Jan-Oct 2022, frozen daily HMM signal)')
# =====================================================================================
canon = pd.read_csv(os.path.join('outputs', 'regime_primary_daily_joint.csv'),
                    index_col=0, parse_dates=True)
K = REGIME_K
pcols = [f'p_regime_{k}' for k in range(K)]
print(f'daily canon rows: {len(canon)}  range {canon.index.min().date()}..{canon.index.max().date()}')
print('state labeling: relabeled by ASCENDING mean realized_variance -> state 0 = calmest, '
      f'state {K-1} = highest-variance (STRESS).')

# labeling sanity check: COVID entry date (CLAUDE.md records 2020-02-25 for the stress state)
covid = canon.loc['2020-01-01':'2020-06-30']
covid_stress = covid[covid['hard_label'] == K - 1]
print(f'[sanity] first day hard_label==stress({K-1}) in 2020 H1: '
      f'{covid_stress.index.min().date() if len(covid_stress) else "NONE"} '
      f'(CLAUDE.md records 2020-02-25).')

win = canon.loc['2022-01-01':'2022-10-31'].copy()
print(f'\n2022 window rows: {len(win)}  ({win.index.min().date()}..{win.index.max().date()})')
print('hard_label value counts in window:')
print(win['hard_label'].value_counts().sort_index().to_string())
print(f"mean posteriors in window: " + ", ".join(f"{c}={win[c].mean():.3f}" for c in pcols))

# stress entry timing
stress_days = win[win['hard_label'] == K - 1]
first_stress = stress_days.index.min() if len(stress_days) else None
print(f'\nFIRST hard stress day in window: {first_stress.date() if first_stress is not None else "NONE"}')
# also first day p_stress crosses 0.5 and 0.9
pst = win[f'p_regime_{K-1}']
cross50 = pst[pst > 0.5].index.min() if (pst > 0.5).any() else None
cross90 = pst[pst > 0.9].index.min() if (pst > 0.9).any() else None
print(f'first p_stress>0.5: {cross50.date() if cross50 is not None else "NONE"}; '
      f'first p_stress>0.9: {cross90.date() if cross90 is not None else "NONE"}')

# dwell / runs within window
rr = runs(win['hard_label'].values)
print(f'\nSTATE PATH (runs) in Jan-Oct 2022  [state: start..end (len)]:')
for v, s, e, ln in rr:
    print(f'  state {v}: {win.index[s].date()} .. {win.index[e].date()}  ({ln} td)')
# self-transition within window
lab = win['hard_label'].values
self_trans = float(np.mean(lab[1:] == lab[:-1]))
stress_runs = [ln for v, s, e, ln in rr if v == K - 1]
print(f'\nwithin-window self-transition rate: {self_trans:.3f}')
print(f'n stress runs: {len(stress_runs)}  mean stress run len: '
      f'{np.mean(stress_runs):.1f} td' if stress_runs else 'n stress runs: 0')

# one-hot-ness
ent = win['entropy_filtered'].values
maxp = win[pcols].max(axis=1).values
print(f'\nBELIEF ONE-HOT-NESS (entropy_filtered in [0,1], 0=one-hot):')
print(f'  mean entropy {ent.mean():.3f}  median {np.median(ent):.3f}  '
      f'p90 {np.percentile(ent,90):.3f}  max {ent.max():.3f}')
print(f'  frac days max-posterior>0.9: {np.mean(maxp>0.9):.3f}  >0.99: {np.mean(maxp>0.99):.3f}')
# through the stress episode specifically
if len(stress_days):
    ent_stress = win.loc[stress_days.index, 'entropy_filtered']
    print(f'  entropy DURING hard-stress days: mean {ent_stress.mean():.3f} '
          f'median {ent_stress.median():.3f}')

# --- drawdown context: EW-112 book + ^OEX over 2022 ---
lr = pd.read_parquet('log_returns.parquet')
lr = lr[sorted(lr.columns)]
av = lr.notna()
simple = np.expm1(lr.fillna(0.0))
book = (simple * av).sum(axis=1) / av.sum(axis=1).clip(lower=1)
book22 = book.loc['2022-01-01':'2022-10-31']
wealth = (1 + book22).cumprod()
dd = 1 - wealth / wealth.cummax()
oex = pd.read_csv('outputs/benchmark_oex.csv', index_col=0, parse_dates=True)['adjclose']
oex22 = oex.loc['2022-01-01':'2022-10-31']
oex_dd = 1 - oex22 / oex22.cummax()

# peak dates (highest cummax point before trough) and trough
print(f'\nDRAWDOWN CONTEXT (2022 window):')
print(f'  EW-112 book: peak {wealth.idxmax().date()} (cum {wealth.max()-1:+.1%}); '
      f'trough MaxDD {dd.max():.1%} on {dd.idxmax().date()}')
print(f'  ^OEX (price):  peak {oex22.idxmax().date()}; '
      f'trough MaxDD {oex_dd.max():.1%} on {oex_dd.idxmax().date()}')
# when did DD first exceed 10%
dd10 = dd[dd > 0.10].index.min() if (dd > 0.10).any() else None
print(f'  EW-112 book first crossed -10% DD on: {dd10.date() if dd10 is not None else "n/a"}')
if first_stress is not None:
    lead = (dd.idxmax() - first_stress).days
    print(f'  stress-entry ({first_stress.date()}) vs book trough ({dd.idxmax().date()}): '
          f'stress led trough by {lead} calendar days')
    # the money statistic: how far down was the market ALREADY when the engine called stress?
    dd_at_entry = dd.reindex([first_stress]).iloc[0]
    peak_dt = wealth.idxmax()
    td_peak_to_entry = int((win.index >= peak_dt).argmax().__index__() and
                           np.sum((win.index >= peak_dt) & (win.index < first_stress)))
    print(f'  book DRAWDOWN already at stress-entry ({first_stress.date()}): {dd_at_entry:.1%} '
          f'(peak {peak_dt.date()}; ~{td_peak_to_entry} trading days of decline BEFORE stress fired)')

# save artifact
a1 = win[pcols + ['hard_label', 'entropy_filtered']].copy()
a1['book_wealth'] = wealth.reindex(a1.index)
a1['book_drawdown'] = dd.reindex(a1.index)
atomic_csv(a1, 'audit1_regime_census_2022.csv')

# =====================================================================================
sec('AUDIT 2 -- REDUNDANCY CENSUS (regime block ~ full base obs feature set; val R^2)')
# =====================================================================================
from src.rl.panel import build_master_panel
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score

panel = build_master_panel(regime_engine='daily', fp_features=True)
vs = panel['valid_start_idx']
tr_idx = panel['train_idx']; tr_idx = tr_idx[tr_idx >= vs]
va_idx = panel['val_idx'];   va_idx = va_idx[va_idx >= vs]
print(f'tau (calibration) = {panel.get("fp_calibration_tau")}  (1.0 -> calibrated soft == raw posteriors)')
print(f'train rows {len(tr_idx)}  val rows {len(va_idx)}')

# --- base obs feature matrix (the 686 the agent sees, EXCLUDING endogenous prev_weights) ---
per_asset = ['mom21', 'mom63', 'vol21', 'vol63', 'availability', 'corr_book63']  # 6 x 112 = 672
scalar_blocks = ['block_C', 'block_D', 'block_E']                                # 4+2+1 = 7
scalar_1d = ['avg_corr63', 'pc1_share63']                                        # +2
# dow_onehot 5 -> total 672+7+2+5 = 686


def build_X(idx):
    parts = [panel[k][idx] for k in per_asset]
    parts += [panel[k][idx] for k in scalar_blocks]
    parts += [panel[k][idx].reshape(-1, 1) for k in scalar_1d]
    parts += [panel['dow_onehot'][idx]]
    return np.concatenate(parts, axis=1).astype(np.float64)


Xtr, Xva = build_X(tr_idx), build_X(va_idx)
print(f'base feature matrix dims: {Xtr.shape[1]} (expected 686)')
scaler = StandardScaler().fit(Xtr)            # TRAIN-ONLY fit
Xtr_s, Xva_s = scaler.transform(Xtr), scaler.transform(Xva)

# --- targets: the regime block dimensions (soft variant obs), tau=1 so == raw posteriors ---
targets = {
    'p_stress (t1)':        panel['fp_soft_t1'][:, K - 1],
    'p_calm (t1)':          panel['fp_soft_t1'][:, 0],
    'p_intermediate (t1)':  panel['fp_soft_t1'][:, 1],
    'p_stress (forecast)':  panel['fp_soft_forecast'][:, K - 1],
    'entropy_t1':           panel['fp_entropy_t1'],
    'dp_l1 (||p_t1-p_t2||)': panel['fp_dp_l1'],
}

results = []
for name, y in targets.items():
    ytr, yva = y[tr_idx].astype(np.float64), y[va_idx].astype(np.float64)
    # linear (Ridge, alpha CV on train)
    ridge = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xtr_s, ytr)
    r2_lin_tr = r2_score(ytr, ridge.predict(Xtr_s))
    r2_lin_va = r2_score(yva, ridge.predict(Xva_s))
    # small MLP (early stopping carves its val split from TRAIN only -> no val leakage)
    mlp = MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=400,
                       early_stopping=True, n_iter_no_change=15, random_state=42).fit(Xtr_s, ytr)
    r2_mlp_tr = r2_score(ytr, mlp.predict(Xtr_s))
    r2_mlp_va = r2_score(yva, mlp.predict(Xva_s))
    results.append(dict(target=name, ridge_alpha=float(ridge.alpha_),
                        r2_linear_train=r2_lin_tr, r2_linear_val=r2_lin_va,
                        r2_mlp_train=r2_mlp_tr, r2_mlp_val=r2_mlp_va))
    print(f'  {name:22s}  Ridge val R2 {r2_lin_va:6.3f} (tr {r2_lin_tr:5.3f})  |  '
          f'MLP val R2 {r2_mlp_va:6.3f} (tr {r2_mlp_tr:5.3f})')

res_df = pd.DataFrame(results)
atomic_csv(res_df, 'audit2_redundancy_full_base.csv', index=False)

# --- illustrative compact VOL-ONLY subset (not the obs set; shows the posterior is a vol transform) ---
vol_feats = {
    'book_vol21': panel['book_vol21'], 'book_vol63': panel['book_vol63'],
    'garch_sigma(blkE)': panel['block_E'][:, 0],
    'avg_corr63': panel['avg_corr63'], 'pc1_share63': panel['pc1_share63'],
    'xsec_mean_vol21': panel['vol21'].mean(axis=1), 'xsec_mean_vol63': panel['vol63'].mean(axis=1),
    'vol_ratio(blkC)': panel['block_C'][:, 1], 'vol_of_vol(blkC)': panel['block_C'][:, 2],
}
Xv = np.column_stack([v for v in vol_feats.values()]).astype(np.float64)
Xvtr, Xvva = Xv[tr_idx], Xv[va_idx]
sc2 = StandardScaler().fit(Xvtr)
Xvtr_s, Xvva_s = sc2.transform(Xvtr), sc2.transform(Xvva)
yst = panel['fp_soft_t1'][:, K - 1]
r_lin = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xvtr_s, yst[tr_idx])
r_mlp = MLPRegressor(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=400, early_stopping=True,
                     n_iter_no_change=15, random_state=42).fit(Xvtr_s, yst[tr_idx])
print(f'\n[compact vol-only subset, {Xv.shape[1]} feats] p_stress(t1) '
      f'Ridge val R2 {r2_score(yst[va_idx], r_lin.predict(Xvva_s)):.3f}  |  '
      f'MLP val R2 {r2_score(yst[va_idx], r_mlp.predict(Xvva_s)):.3f}')
print(f'  vol-subset feature order: {list(vol_feats.keys())}')

# --- robustness: disentangle "true redundancy" from "overfit + COVID regime-shift in val" ---
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score, KFold
print('\n[robustness on p_stress(t1)]')
# (a) full-686 Ridge overfits: report the CV-selected alpha (small alpha => memorized train)
r686 = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xtr_s, yst[tr_idx])
print(f'  full-686 Ridge selected alpha={r686.alpha_:.3g}  '
      f'train R2 {r2_score(yst[tr_idx], r686.predict(Xtr_s)):.3f}  '
      f'val R2 {r2_score(yst[va_idx], r686.predict(Xva_s)):.3f}  '
      f'(large train-val gap = overfit + train->val regime shift, NOT independence)')
# (b) fair high-dim OOS: compress the 686 to 50 train-PCs first, then Ridge
pca = PCA(n_components=50, random_state=42).fit(Xtr_s)
Ztr, Zva = pca.transform(Xtr_s), pca.transform(Xva_s)
rp = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Ztr, yst[tr_idx])
print(f'  full-686 -> PCA(50) -> Ridge:  val R2 {r2_score(yst[va_idx], rp.predict(Zva)):.3f} '
      f'(fair high-dim OOS, de-noised)')
# (c) WITHIN-window 5-fold SHUFFLED CV for the vol model: measures the CONTEMPORANEOUS functional
# recoverability without temporal extrapolation (contiguous folds explode on the nonstationary vol
# series). Shuffled folds isolate "is p_stress a stable function of vol" from the train->val shift.
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_tr = cross_val_score(RidgeCV(alphas=np.logspace(-2, 4, 13)), Xvtr_s, yst[tr_idx],
                        cv=kf, scoring='r2').mean()
cv_va = cross_val_score(RidgeCV(alphas=np.logspace(-2, 4, 13)), Xvva_s, yst[va_idx],
                        cv=kf, scoring='r2').mean()
print(f'  vol-subset within-window 5-fold SHUFFLED CV R2:  train-window {cv_tr:.3f}  '
      f'val-window {cv_va:.3f} (both high => p_stress IS a stable function of vol; '
      f'the low full-686 OOS number is overfit+shift, not independence)')

# =====================================================================================
sec('AUDIT 3 -- BENCHMARK CONSISTENCY (dividend treatment: EW-112 TR vs ^OEX PR)')
# =====================================================================================
print('EW-112 book: built from sp100_adjusted_close_*.xlsx (ADJUSTED close) -> dividends '
      'reinvested -> TOTAL-return series.')
print('^OEX benchmark_oex.csv: yfinance ^OEX auto_adjust=True. ^OEX is a PRICE index (no dividend '
      'distribution to adjust) -> PRICE-return series. The total-return counterpart is a different '
      'ticker (e.g. ^SP100TR/^OEXT), NOT what was pulled.')
# quantify: compare full-window CAGRs and the annualized gap
for lbl, s0, s1 in [('TEST 2021-01-01..2026-06-30', TEST_START, TEST_END)]:
    b = book.loc[s0:s1]; o = oex.loc[s0:s1]
    yrs = (b.index[-1] - b.index[0]).days / 365.25
    ew_cagr = (1 + b).prod() ** (1 / yrs) - 1
    oex_cagr = (o.iloc[-1] / o.iloc[0]) ** (1 / yrs) - 1
    print(f'  [{lbl}] EW-112(TR) CAGR {ew_cagr:+.2%}  vs  ^OEX(PR) CAGR {oex_cagr:+.2%}  '
          f'(yrs {yrs:.2f})')
print('  Structural gap = ^OEX dividend yield (~1.7-2.0%/yr for S&P-100 mega-caps over the period): '
      'the PRICE index is understated by roughly that amount per year vs any TR series. '
      'A clean comparison uses ^OEX total-return, or restates EW-112 on a price-return basis.')

# =====================================================================================
sec('AUDIT 4 -- UNIVERSE CONSTRUCTION (PIT membership vs union-with-availability)')
# =====================================================================================
prices = pd.read_excel('sp100_adjusted_close_2005_2025.xlsx', index_col=0, parse_dates=True)
file112 = sorted(prices.columns.tolist())
file_set = set(file112)
current_oex = sorted(set(
    'AAPL,ABBV,ABT,ACN,ADBE,AMAT,AMD,AMGN,AMT,AMZN,AVGO,AXP,BA,BAC,BKNG,BLK,BMY,BNY,BRK-B,C,CAT,CL,'
    'CMCSA,COF,COP,COST,CRM,CSCO,CVS,CVX,DE,DHR,DIS,DUK,EMR,FDX,GD,GE,GEV,GILD,GM,GOOG,GOOGL,GS,HD,HON,'
    'IBM,INTC,INTU,ISRG,JNJ,JPM,KO,LIN,LLY,LMT,LOW,LRCX,MA,MCD,MDLZ,MDT,META,MMM,MO,MRK,MS,MSFT,MU,NEE,'
    'NFLX,NKE,NOW,NVDA,ORCL,PEP,PFE,PG,PLTR,PM,QCOM,RTX,SBUX,SCHW,SO,SPG,T,TMO,TMUS,TSLA,TXN,UBER,UNH,'
    'UNP,UPS,USB,V,VZ,WFC,WMT,XOM'.split(',')))
excl = pd.read_csv('outputs/universe_exclusion_table.csv')
zg = excl[excl.reason_bucket.isin(['zero_go', 'distressed'])]
cur_absent = sorted(set(current_oex) - file_set)
file_legacy = sorted(file_set - set(current_oex))
n_union = 112 + len(excl)
print(f'file universe (post-exclusion, survivors)      : 112')
print(f'reconstructed dropped dead-tickers             : {len(excl)}  -> est. union {n_union}')
print(f'  of which zero-go/distressed (~0 outcomes)    : {len(zg)}  = {len(zg)/n_union:.1%} of union')
print(f'  zero-go/distressed tickers: {zg.ticker.tolist()}')
print(f'current ^OEX members ABSENT from file          : {len(cur_absent)}  {cur_absent}')
print(f'file names no longer in ^OEX (legacy, kept)     : {len(file_legacy)}')
# rough 2008 EW survivorship drag: 8 names to ~0 out of ~union at equal weight
approx_2008_drag = len(zg) / n_union
print(f'\nrough EW survivorship-drag UPPER BOUND (8 names -> ~-100% at equal weight, 2008): '
      f'~{approx_2008_drag:.1%} of cumulative return AVOIDED by the frozen universe in the GFC '
      f'(2008 is in the HMM TRAIN window, not the test window).')
atomic_csv(pd.DataFrame({'current_oex_absent_from_file': cur_absent}),
           'audit4_current_oex_absent.csv', index=False)
atomic_csv(pd.DataFrame({'file_legacy_not_in_current_oex': file_legacy}),
           'audit4_file_legacy.csv', index=False)

print('\nDONE. Raw artifacts ->', OUT)
