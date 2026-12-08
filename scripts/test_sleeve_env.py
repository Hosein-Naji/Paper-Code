#!/usr/bin/env python
"""DESIGN_V6_SLV1 §5.1 -- SleevePortfolioEnv known-answer mechanics tests. Torch-free.
Run: python scripts/test_sleeve_env.py  (exit!=0 on failure)."""
import os, sys
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.config import (NUM_ASSETS, REGIME_K, RF_DAILY, LEVERAGE_MAX, SLEEVE_LEVERAGE_MAX, RUIN_LEVEL,
                        FP_FREEZE_DAYS, REWARD_SCALE, LAMBDA_CAP, MARGIN_RATE_DAILY, FORCED_SALE_COST,
                        DELEV_TARGET_RATIO, MAINTENANCE_MARGIN)
from src.rl.sleeve_env import SleevePortfolioEnv, NUM_SLEEVES
from src.rl.env import margin_call_threshold

PASS = []
def check(name, cond, d=''):
    PASS.append(bool(cond)); print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {d}")


def synth_panel(daily_rets, members=None, T=None):
    """Minimal panel for mechanics tests. daily_rets: (T,N) LOG returns. Dummy obs blocks."""
    T = daily_rets.shape[0] if T is None else T
    N = NUM_ASSETS
    members = members or [np.arange(k*N//6, (k+1)*N//6) for k in range(6)]
    avail = np.ones((T, N), np.float32)
    simple = np.expm1(daily_rets)
    book = (simple * avail).sum(1) / avail.sum(1)
    dates = pd.date_range('2010-01-04', periods=T, freq='B')   # Mondays start weeks
    z1 = np.zeros(T, np.float32); z6 = np.zeros((T, 6), np.float32); zK = np.zeros((T, REGIME_K), np.float32)
    p = dict(daily_returns=daily_rets.astype(np.float32), availability=avail, book_ret=book.astype(np.float32),
             dates=dates, sleeve_members=members, contemporaneous_hard_regime=np.zeros(T, int),
             sleeve_mom21=z6, sleeve_vol21=z6, book_mom21=z1, book_mom63=z1, book_vol21=z1, book_vol63=z1,
             garch_sigma=z1, avg_corr63=z1, pc1_share63=z1, dd_from_peak=z1, days_under_water=z1,
             slv1_soft_fc=zK+1./REGIME_K, slv1_soft_t1=zK+1./REGIME_K, slv1_soft_t2=zK+1./REGIME_K,
             slv1_entropy=z1, slv1_dp_l1=z1, slv1_sigma_mix=z1, slv1_hard_fc=np.zeros(T,int),
             slv1_hard_t1=np.zeros(T,int), slv1_hard_t2=np.zeros(T,int), slv1_switch=z1,
             slv1_sigma_argmax=z1, macro_raw=np.zeros((T,4),np.float32), sigma_s=np.array([.006,.007,.018]))
    p['valid_start_idx'] = 0
    p['train_idx'] = np.arange(T); p['val_idx'] = np.arange(T); p['test_idx'] = np.arange(T)
    return p


# ---------------- real panel: dims, EW identity, cap, feasibility ----------------
print('building real sleeve panel ...')
from src.rl.sleeve_panel import build_sleeve_panel
panel = build_sleeve_panel()

print('\nTEST A -- obs dims per arm (28 base + 12/11/0/4)')
for arm, dim in [('soft', 40), ('hard', 39), ('none', 28), ('macro_raw', 32)]:
    e = SleevePortfolioEnv(panel, 'val', arm, seed=0)
    o = e.reset()
    check(f'{arm} obs_dim={dim}', o.shape == (dim,), f'got {o.shape}')

print('\nTEST A2 -- Rev 3.2 uniform obs clipping: env obs within the arm train p1/p99 bounds')
if 'obs_clip_bounds' in panel:
    for arm in ('soft', 'macro_raw'):
        e = SleevePortfolioEnv(panel, 'val', arm, seed=0); o = e.reset()
        lo, hi = e.obs_clip
        check(f'{arm} val obs within train p1/p99 clip bounds',
              bool(((o >= lo - 1e-4) & (o <= hi + 1e-4)).all()))
else:
    check('obs_clip_bounds attached to panel (config obs_clip=train_p1p99)', False, 'obs_clip disabled?')

print('\nTEST B -- _target_weights EW identity: w_k=N_k/N_avail, L=1 -> per-name 1/N_avail = EW book')
e = SleevePortfolioEnv(panel, 'val', 'none', seed=0); e.reset()
day = panel['val_idx'][panel['val_idx'] >= panel['valid_start_idx']][10]
avail = panel['availability'][day]; Nav = avail.sum()
wk = np.array([ (avail[m] > 0).sum() / Nav for m in panel['sleeve_members'] ])
v = e._target_weights(wk, 1.0, avail)
book = float(np.dot(v, np.expm1(panel['daily_returns'][day])))
book_ref = float((np.expm1(panel['daily_returns'][day]) * avail).sum() / Nav)
check('per-name weight == 1/N_avail on live names', np.allclose(v[avail > 0], 1.0/Nav) and np.allclose(v[avail==0],0),
      f'max|dev|={np.abs(v[avail>0]-1/Nav).max():.2e}')
check('sum(v)==L==1', abs(v.sum() - 1.0) < 1e-9)
check('portfolio return == EW-112 book_ret', abs(book - book_ref) < 1e-9, f'|d|={abs(book-book_ref):.2e}')

print('\nTEST C -- dual concentration cap known answer min(0.5, 0.2*N_k/L)')
e2 = SleevePortfolioEnv(panel, 'val', 'none', seed=0)
# synthetic avail: sleeve0 has 3 live names, others 20; L=3 -> cap0=min(.5,.2*3/3)=.2; put w0=.5 -> excess .3
av = np.zeros(NUM_ASSETS);
for k, m in enumerate(e2.members):
    av[m[:3 if k == 0 else 20]] = 1.0
w = np.zeros(6); w[0] = 0.5; w[1] = 0.5
pen, exc = e2._cap_penalty(w, 3.0, av)
cap0 = min(0.5, 0.2*3/3.0); cap1 = min(0.5, 0.2*20/3.0)
exp_exc = max(0.5-cap0,0)+max(0.5-cap1,0)
check('cap_excess known answer', abs(exc - exp_exc) < 1e-9, f'got {exc:.4f} exp {exp_exc:.4f}')
check('cap penalty = R*lambda*excess', abs(pen - REWARD_SCALE*LAMBDA_CAP*exp_exc) < 1e-9)

print('\nTEST D -- panel feasibility: sum_k min(0.5, 0.2*N_{k,t}/L) >= 1 for all valid days, L in {1,2,3}')
vs = panel['valid_start_idx']; alldays = np.concatenate([panel['train_idx'], panel['val_idx'], panel['test_idx']])
alldays = alldays[alldays >= vs]
worst = {L: np.inf for L in (1.0, 2.0, 3.0)}
for d in alldays:
    av = panel['availability'][d]
    Ns = np.array([(av[m] > 0).sum() for m in panel['sleeve_members']])
    for L in (1.0, 2.0, 3.0):
        worst[L] = min(worst[L], np.minimum(0.5, 0.2*Ns/L).sum())
check('feasibility sum(cap_k) >= 1 (L=1,2,3)', all(worst[L] >= 1.0 for L in worst), f'min sums {{{", ".join(f"L{int(L)}:{worst[L]:.2f}" for L in worst)}}}')

# ---------------- synthetic: financing, drift, freeze, margin ----------------
print('\nTEST E -- financing: L=0 (all cash) week -> weekly return == (1+rf)^ndays - 1')
sp = synth_panel(np.zeros((40, NUM_ASSETS), np.float32))
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, episode_length_weeks=1); e.reset()
_, r, _, info = e.step(np.concatenate([np.ones(6)/6, [0.0]]))
nd = len(e.weeks[0])
check('L=0 weekly return == compounded rf', abs(info['portfolio_return'] - ((1+RF_DAILY)**nd - 1)) < 1e-9,
      f"got {info['portfolio_return']:.2e} exp {(1+RF_DAILY)**nd-1:.2e}")

print('\nTEST F -- buy-and-hold drift: after a +r day, sum(v) grows to (L+risky_pnl)/(1+port_ret)')
r0 = np.full((40, NUM_ASSETS), np.log(1.05), np.float32)   # every name +5%/day (log)
sp = synth_panel(r0)
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, episode_length_weeks=1); e.reset()
# manual one-day drift check via internal state after a full week
_, _, _, info = e.step(np.concatenate([np.ones(6)/6, [1.0]]))
# with all +5% simple and L=1, cash=0: port_ret day0 = 0.05 (minus day0 turnover cost); leverage stays ~1
check('gross exposure ~ 1 (L=1, buy-and-hold, cash=0 stays fully invested)', abs(info['leverage'] - 1.0) < 0.02,
      f"mean gross {info['leverage']:.4f}")

print('\nTEST G -- forced-flat freeze: L=1, -19%/day 5 days -> equity<=0.35 triggers freeze (no margin call at L<=1)')
r0 = np.full((30, NUM_ASSETS), np.log(1 - 0.19), np.float32)
sp = synth_panel(r0)
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, episode_length_weeks=3); e.reset()
_, _, _, i1 = e.step(np.concatenate([np.ones(6)/6, [1.0]]))
check('freeze triggered within week 1 (equity<=0.35)', i1['n_freezes'] == 1 and e.freeze_remaining > 0,
      f"n_freezes {i1['n_freezes']} freeze_remaining {e.freeze_remaining} equity {e.equity:.3f}")
check('no margin call at L<=1', not i1['margin_called'])
_, _, _, i2 = e.step(np.concatenate([np.ones(6)/6, [1.0]]))   # week 2: all frozen
check('week 2 fully frozen (flat rf days)', i2['n_frozen_days'] == len(e.weeks[1]))

print('\nTEST H0 (Rev 3.6 cap-1 INERTNESS) -- at L_max=1 the margin machinery NEVER triggers (provably inert)')
# Margin-inert proof (run-log row 57 / METHODOLOGY §4.1): at L<=1 the one-day trigger is
# x < -(1-0.25)/0.75 = -1.0 -- UNREACHABLE, since a book return is > -100%; DELEV_TARGET_RATIO = 1/1 = 1.0
# leaves no deleveraging headroom; and L<=1 => debt = (L-1)*E <= 0, so there is never a borrowed position
# for margin to act on. The env clips L to SLEEVE_LEVERAGE_MAX=1, so gross never exceeds 1.
check('H0 margin trigger inactive at L<=1 (returns -inf; algebraic threshold -1.0 is itself unreachable)',
      margin_call_threshold(1.0) == float('-inf'))
_inert = True
for _drop in (0.10, 0.30, 0.50, 0.66, 0.90):
    _r = np.zeros((6, NUM_ASSETS), np.float32); _r[0] = np.log(1 - _drop)
    _e = SleevePortfolioEnv(synth_panel(_r), 'val', 'none', seed=0, decision_freq='daily'); _e.reset()
    _, _, _, _i = _e.step(np.concatenate([np.ones(6) / 6, [1.0]]))   # request L=1 (env clip is a no-op)
    _inert &= (_i['forced_delev_step'] == 0 and _i['n_forced_delev'] == 0)
check('H0 cap-1 inertness: forced-delev NEVER fires at L<=1 across the return range (freeze catches severe drops)', _inert)

# ---- TEST H-M: MIGRATED (Rev 3.6). The breach/forced-delever machinery is UNREACHABLE in production at
# cap 1 (TEST H0), but remains in shipped code, so it stays tested by INJECTING L>1 directly at unit level:
# temporarily set the sleeve_env module cap to 2 (and DELEV_TARGET_RATIO to 1/2) so the env's own breach
# path runs at L=2, then restore cap 1. Each check below is a property of the MACHINERY, not of Rev 3.6. ----
import src.rl.sleeve_env as _SE
_LM, _DTR = 2.0, 0.5
_SAVED_CAP = (_SE.SLEEVE_LEVERAGE_MAX, _SE.DELEV_TARGET_RATIO)
_SE.SLEEVE_LEVERAGE_MAX, _SE.DELEV_TARGET_RATIO = _LM, _DTR

print('\nTEST H -- Rev 3.4 forced partial deleveraging: single breach restores L=L_max (NON-terminal)')
# At L=2 a breach needs a one-day book return < -1/3 (= -66% equity). To exercise the delever WITHOUT
# co-triggering the 0.35 freeze, grow equity above 1 first (2 daily +30% steps), then a -34% day.
r0 = np.zeros((6, NUM_ASSETS), np.float32); r0[0] = np.log(1.3); r0[1] = np.log(1.3); r0[2] = np.log(1 - 0.34)
sp = synth_panel(r0)                                        # 6 days -> daily mode needs len(weeks)>5
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, decision_freq='daily'); e.reset()
for _ in range(2):
    e.step(np.concatenate([np.ones(6)/6, [2.0]]))           # grow equity to ~2.5 (no breach on up days)
_, _, done, info = e.step(np.concatenate([np.ones(6)/6, [2.0]]))   # the -34% breach day
check('breach -> exactly 1 forced-delev event, no freeze (equity stayed > 0.35)',
      info['forced_delev_step'] == 1 and info['n_freezes'] == 0, f"events={info['forced_delev_step']} freezes={info['n_freezes']} eq={e.equity:.3f}")
check('episode NOT done, NOT ruined, NOT margin-called (terminal removed)',
      (not done) and (info['ruined'] is False) and (info['margin_called'] is False))
check('post-liquidation leverage restored to injected L_max +-1e-9',
      abs(e.v.sum() - _LM) < 1e-9, f'sum(v)={e.v.sum():.12f} injected_L_max={_LM}')

print('\nTEST H2 -- cost identity + evaluator consumes post-liquidation net_ret')
# gross-net identity on the breach day: net_ret_final + tc + forced_sale == risky_pnl + financing.
# Use the float32 return the env actually saw on the breach day (day index 2) so the identity is exact.
x = float(np.expm1(sp['daily_returns'][2, 0]))
gross0 = 2.0
risky_pnl = gross0 * x
financing = (1.0 - gross0) * MARGIN_RATE_DAILY
lhs = info['daily_returns'][0] + info['cost_tc'] + info['cost_forced_sale']
check('gross-net cost identity per day', abs(lhs - (risky_pnl + financing)) < 1e-7,
      f'lhs {lhs:.9f} rhs {risky_pnl+financing:.9f}')
check('daily_returns (what the evaluator consumes) includes the forced-sale cost',
      info['cost_forced_sale'] > 0 and info['daily_returns'][0] < risky_pnl + financing)

print('\nTEST I -- consecutive breaches: two -34% days each delever (grown equity so both fire before any freeze)')
r0 = np.zeros((6, NUM_ASSETS), np.float32)                  # 6 days -> daily mode needs len(weeks)>5
r0[0] = np.log(1.3); r0[1] = np.log(1.3); r0[2] = np.log(1.3); r0[3] = np.log(1-0.34); r0[4] = np.log(1-0.34)
sp = synth_panel(r0)
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, decision_freq='daily'); e.reset()
for _ in range(3):
    e.step(np.concatenate([np.ones(6)/6, [2.0]]))           # grow equity to ~3.3
e.step(np.concatenate([np.ones(6)/6, [2.0]]))               # breach 1 (equity ~1.05, no freeze)
_, _, _, iC = e.step(np.concatenate([np.ones(6)/6, [2.0]]))  # breach 2 (fresh -34% required)
check('two consecutive breach days -> cumulative n_forced_delev == 2', iC['n_forced_delev'] == 2, f"n={iC['n_forced_delev']}")

print('\nTEST J -- delta->1 full liquidation + 1e-6 floor + 0.35 freeze catches the severe path (non-terminal)')
r0 = np.zeros((6, NUM_ASSETS), np.float32); r0[0] = np.log(1 - 0.60)   # -60% at L=2 -> equity ~0
sp = synth_panel(r0)
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, decision_freq='daily'); e.reset()
_, _, done, info = e.step(np.concatenate([np.ones(6)/6, [2.0]]))
check('breach event recorded on the catastrophic day', info['forced_delev_step'] == 1)
check('equity floored strictly > 0 (1e-6 numerical guard, never negative)', e.equity > 0.0, f'eq={e.equity:.2e}')
check('severe path caught by the 0.35 freeze (non-terminal), episode continues',
      info['n_freezes'] == 1 and (not done) and (info['ruined'] is False))

print('\nTEST K -- no forced-delev during a freeze (frozen days are flat, gross=0)')
r0 = np.zeros((30, NUM_ASSETS), np.float32); r0[0] = np.log(1 - 0.60)   # week1 day0 -> freeze; then flat (6 weeks)
sp = synth_panel(r0)
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, episode_length_weeks=3); e.reset()
_, _, _, iA = e.step(np.concatenate([np.ones(6)/6, [2.0]]))   # week1: freeze triggered
_, _, _, iB = e.step(np.concatenate([np.ones(6)/6, [2.0]]))   # week2: fully frozen
check('week2 fully frozen (flat rf days)', iB['n_frozen_days'] == len(e.weeks[1]))
check('no forced-delev while frozen', iB['forced_delev_step'] == 0 and iB['n_forced_delev'] == iA['n_forced_delev'])

print('\nTEST L (A-11) -- decision-day turnover computed against DRIFTED pre-trade weights')
r0 = np.zeros((30, NUM_ASSETS), np.float32)          # 6 weeks (weekly mode needs len(weeks)>5)
sl0 = np.arange(0, NUM_ASSETS // 6)                  # sleeve-0 names
r0[0:5, sl0] = np.log(1.5)                            # week-1: sleeve 0 up 50%/day -> book drifts sleeve-0-heavy
sp = synth_panel(r0)
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, episode_length_weeks=2); e.reset()
ew = np.concatenate([np.ones(6) / 6, [1.0]]).astype(np.float32)
e.step(ew)                                            # week 1 (rebalance to EW L=1, then daily drift)
v_drifted = e.v.copy()                                # DRIFTED pre-trade weights at the start of week 2
target2 = e._target_weights(np.ones(6) / 6, 1.0, sp['availability'][e.weeks[1][0]])
exp_turn = float(np.abs(target2 - v_drifted).sum())
_, _, _, iL = e.step(ew)                              # week 2 decision day: turnover vs the drifted book
check('A-11 turnover == |target - DRIFTED pre-trade weights| (not vs 0 or the prior target)',
      abs(iL['turnover'] - exp_turn) < 1e-9, f"got {iL['turnover']:.6f} exp {exp_turn:.6f}")
check('A-11 drift is non-trivial (sleeve-0 concentration built up > 0.5)', v_drifted[sl0].sum() > 0.5)

print('\nTEST M (A-12) -- breach-day full accounting: post-breach margin ratio == e* under joint costs')
r0 = np.zeros((6, NUM_ASSETS), np.float32); r0[0] = np.log(1.3); r0[1] = np.log(1.3); r0[2] = np.log(1 - 0.34)
sp = synth_panel(r0)
e = SleevePortfolioEnv(sp, 'val', 'none', seed=0, decision_freq='daily'); e.reset()
for _ in range(2): e.step(np.concatenate([np.ones(6) / 6, [2.0]]))   # grow equity so the breach doesn't co-freeze
_, _, _, iM = e.step(np.concatenate([np.ones(6) / 6, [2.0]]))         # the -34% breach day
e_ratio_post = 1.0 / e.v.sum()                                        # equity/position = 1/gross (fraction-of-equity)
check('A-12 post-breach margin ratio e == e* = 1/injected_L_max (net of financing + tc + forced-sale, residual < 1e-9)',
      abs(e_ratio_post - _DTR) < 1e-9, f"e={e_ratio_post:.10f} e*={_DTR} residual={e_ratio_post-_DTR:.2e}")
check('A-12 breach day carried all three cost components jointly (financing<0, tc>0, forced-sale>0)',
      iM['cost_financing'] < 0 and iM['cost_tc'] > 0 and iM['cost_forced_sale'] > 0,
      f"fin={iM['cost_financing']:.5f} tc={iM['cost_tc']:.5f} forced={iM['cost_forced_sale']:.5f}")

# ---- restore the production cap (Rev 3.6 cap 1) after the injected-L>1 machinery block ----
_SE.SLEEVE_LEVERAGE_MAX, _SE.DELEV_TARGET_RATIO = _SAVED_CAP

print('\n' + ('ALL PASS' if all(PASS) else 'SOME FAILED') + f'  ({sum(PASS)}/{len(PASS)})')
sys.exit(0 if all(PASS) else 1)
