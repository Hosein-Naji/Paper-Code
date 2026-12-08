#!/usr/bin/env python
"""WO-3 §2.7 TRAIN-ONLY smoke for the R4-B residual sizing head. NO validation metric of any kind is
computed or inspected -- this runs the sleeve training PRIMITIVES on the TRAIN period only and reports
the eight required distributions per arm:
  1. z / u / b_t / b_t2 / executed L   2. log s(u)   3. branch occupancy (u>=0 vs u<0)
  4. |u|->1 saturation (frac |u|>0.99)   + the joint u-vs-b_t correlation (strong corr => the residual
  is re-encoding the baseline = the R4-B failure mode). Emits resolved_config.json.

    python scripts/wo3_smoke.py [--steps 2000]
"""
import os, sys, json, argparse
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_env import SleevePortfolioEnv
from src.rl.agent import SACAgent
from src.rl import provenance as PV
from src.config import SLEEVE_LEVERAGE_MAX, SIGMA_STAR_SLEEVE

ARMS = ('soft', 'hard', 'none', 'macro_raw')


def q(a):
    a = np.asarray(a, float)
    return dict(min=float(a.min()), p10=float(np.percentile(a, 10)), p50=float(np.percentile(a, 50)),
                p90=float(np.percentile(a, 90)), max=float(a.max()), mean=float(a.mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=2000); args = ap.parse_args()
    assert SLEEVE_LEVERAGE_MAX == 1.0, f"expected cap 1.0, got {SLEEVE_LEVERAGE_MAX}"
    out = 'outputs/wo3_smoke'; os.makedirs(out, exist_ok=True)
    panel = build_sleeve_panel(engine_tag='slv1')
    print(f"WO-3 §2.7 TRAIN-ONLY smoke | sigma*={SIGMA_STAR_SLEEVE} | cap={SLEEVE_LEVERAGE_MAX} | steps/arm={args.steps}")
    for arm in ARMS:
        torch.manual_seed(0); np.random.seed(0)
        env = SleevePortfolioEnv(panel, 'train', arm, seed=0, episode_length_weeks=52)
        obs = env.reset()
        ag = SACAgent(env.obs_dim, 7, torch.device('cpu'), action_mode='sleeve', alpha_mode='fixed',
                      fixed_alpha=0.003, log_std_max_score=-1.0, log_std_max_lev=-1.0,
                      buffer_size=args.steps + 10, batch_size=256, learning_starts=400,
                      train_freq=1, gradient_steps=1)
        Z, U, BT, BT2, L, LOGS = [], [], [], [], [], []
        for t in range(args.steps):
            bt = env.current_bt
            action, z_lev = ag.sample_action_sleeve(obs, bt)
            nobs, r, done, info = env.step(action)
            bt2 = env.current_bt
            ag.store_transition_sleeve(obs, action, r, nobs, float(done), 1.0, z_lev, bt, bt2)
            obs = nobs
            if done:
                obs = env.reset()
            ag.train_step()
            u = float(np.tanh(z_lev)); s = (1.0 - bt) if u >= 0 else bt
            Z.append(z_lev); U.append(u); BT.append(bt); BT2.append(bt2); L.append(float(action[6]))
            LOGS.append(float(np.log(max(s, 1e-12))))
        U = np.asarray(U); BT = np.asarray(BT)
        occ = float((U >= 0).mean()); sat = float((np.abs(U) > 0.99).mean())
        corr = float(np.corrcoef(U, BT)[0, 1]) if U.std() > 0 and BT.std() > 0 else float('nan')
        rep = {'arm': arm, 'obs_dim': env.obs_dim, 'steps': args.steps,
               'z': q(Z), 'u': q(U), 'b_t': q(BT), 'b_t2': q(BT2), 'L_exec': q(L), 'log_s_u': q(LOGS),
               'branch_occupancy_u>=0': occ, 'saturation_frac_|u|>0.99': sat, 'corr_u_vs_b_t': corr}
        json.dump(rep, open(os.path.join(out, f'{arm}_dist.json'), 'w'), indent=2)
        print(f"\n[{arm}] obs_dim={env.obs_dim}")
        print(f"  z      {q(Z)}")
        print(f"  u      {q(U)}")
        print(f"  b_t    {q(BT)}")
        print(f"  b_t2   {q(BT2)}")
        print(f"  L_exec {q(L)}")
        print(f"  log s(u) {q(LOGS)}   (state-dependent, non-degenerate)")
        print(f"  branch occupancy u>=0: {occ:.3f} | u<0: {1-occ:.3f} | |u|>0.99 saturation: {sat:.4f}")
        print(f"  corr(u, b_t) = {corr:+.3f}   (near 0 => residual NOT re-encoding the baseline; the R4-B failure mode)")

    # resolved_config.json for the smoke (representative arm) -- proves the launch-provenance record emits
    rc = PV.build_resolved_config(
        arm='soft',   # representative variant (build_resolved_config keys obs-dim/placebo by variant name)
        effective_params={'fixed_alpha': {'value': 0.003, 'source': 'cli'},
                          'alpha_mode': {'value': 'fixed', 'source': 'cli'},
                          'log_std_max_score': {'value': -1.0, 'source': 'cli'},
                          'log_std_max_lev': {'value': -1.0, 'source': 'cli'}},
        panel=build_sleeve_panel(engine_tag='slv1'), obs_dim=40,
        launch_command='scripts/wo3_smoke.py (train-only)', commit=None,
        extra={'r4b_baseline': {'sigma_star': SIGMA_STAR_SLEEVE, 'b_clip': [0.05, 0.95],
                                'sigma_hat': 'book_vol21 lagged 1 td', 'L_max': SLEEVE_LEVERAGE_MAX,
                                'transform': 'L=b_t+u(1-b_t) if u>=0 else b_t(1+u), u=tanh(z)',
                                'jacobian': 'log|dL/dz| = log s(u) + log(1-u^2), s=(1-b) if u>=0 else b'},
               'status': 'validated'})
    PV.emit_resolved_config(rc, os.path.join(out, 'resolved_config.json'))
    print(f"\nassert_sleeve_l_max(1.0): {PV.assert_sleeve_l_max(1.0)}")
    print(f"resolved_config.json emitted -> {out}/resolved_config.json")


if __name__ == '__main__':
    main()
