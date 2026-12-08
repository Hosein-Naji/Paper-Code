#!/usr/bin/env python
"""DESIGN_V6_SLV1 §7.2 (§13.6) -- rule-anchored behavior cloning for the sleeve arm. Clones each
arm's SleeveActor to its matched rule on TRAIN, saves the BC actor + the BC-only val readout
(RL gain = final - BC-only). Placebo arms clone on their OWN block-shuffled signal (symmetry).

  python scripts/run_bc.py --engine slv1                         # 4 real arms
  python scripts/run_bc.py --engine slv1 --placebo soft --variants soft   # placebo-soft anchor
Outputs -> outputs/bc_sleeves/<engine>[_placebo_<p>]/<variant>/{bc_actor.pt, bc_metric.json}."""
import os, sys, json, argparse
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_env import SleevePortfolioEnv
from src.rl.bc import run_bc_for_variant, select_weight_decay, macro_raw_from_none
from src.rl.agent import SleeveActor
from src.stats import perf_metrics
from src.rl import provenance as PV                  # Phase 0.2 / WO-1


def bc_only_val(panel, variant, bc_path, device, score_temperature=1.0):
    """Deterministic BC-actor pass over val -> daily-path metrics (the standing BC-only readout)."""
    env = SleevePortfolioEnv(panel, 'val', variant, seed=0)
    obs = env.reset(); obs_dim = env.obs_dim
    actor = SleeveActor(obs_dim, score_temperature=score_temperature).to(device)
    actor.load_state_dict(torch.load(bc_path, map_location=device)); actor.eval()
    daily, levs = [], []; done = False
    with torch.no_grad():
        while not done:
            # Rev 3.6 R4-B (WO-5): the residual sizing map needs the env's frozen baseline at THIS
            # decision day. env.current_bt is read before step() advances it to the next week.
            bt = torch.tensor([[env.current_bt]], dtype=torch.float32, device=device)
            a = actor.act_deterministic(torch.tensor(obs, device=device).unsqueeze(0),
                                        bt).squeeze(0).cpu().numpy()
            obs, _, done, info = env.step(a)
            daily.extend(list(info['daily_returns'])); levs.append(info['leverage'])
    r = np.array(daily); m = {k: perf_metrics(r)[k] for k in ['CAGR', 'Sharpe', 'MaxDD', 'Calmar']}
    m['val_mean_exposure'] = float(np.mean(levs)); m['ruined'] = bool(info['ruined'])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', choices=['slv1', 'gauss'], default='slv1')
    ap.add_argument('--variants', nargs='+', default=['soft', 'hard', 'none', 'macro_raw'])
    ap.add_argument('--placebo', choices=['soft', 'hard'], default=None)
    ap.add_argument('--tau-s', type=float, default=1.0)
    args = ap.parse_args()

    sub = args.engine + (f'_placebo_{args.placebo}' if args.placebo else '')
    root = os.path.join('outputs', 'bc_sleeves', sub); os.makedirs(root, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'building sleeve panel (engine={args.engine} placebo={args.placebo}) ...')
    panel = build_sleeve_panel(engine_tag=args.engine, placebo=args.placebo)

    # Rev 3.3: pick ONE weight decay (same for all arms) on the train-tail criterion; cache so the
    # separate placebo invocations reuse the value selected on the real arms (val never touched).
    wd_cache = os.path.join('outputs', 'bc_sleeves', 'selected_wd.json')
    if os.path.exists(wd_cache):
        wd = float(json.load(open(wd_cache))['weight_decay'])
        print(f'using cached weight_decay={wd:g}')
    else:
        wd, wd_table = select_weight_decay(panel, args.variants, device, score_temperature=args.tau_s)
        json.dump({'weight_decay': wd, 'grid_avg_train_tail_lev_rmse': wd_table,
                   'selected_on': args.variants}, open(wd_cache, 'w'), indent=2)
        print(f'selected weight_decay={wd:g} (train-tail avg levRMSE grid: '
              f'{ {k: round(v, 3) for k, v in wd_table.items()} })')

    # Phase 0.2 (WO-1 addendum item 7): resolve panel_hash + per-arm obs_dim and emit resolved_config.json
    # with a `status` field BEFORE any BC cloning work. Fail-closed on obs-dim / data-manifest mismatch.
    import subprocess
    p_hash = PV.arm_panel_hash(panel)
    arm_dims = {v: int(SleevePortfolioEnv(panel, 'val', v, seed=0).obs_dim) for v in args.variants}
    status = 'validated'
    try:
        PV.check_data_manifest()
        for v in args.variants:
            PV.assert_obs_dim(('placebo_' + args.placebo) if args.placebo else v, arm_dims[v])
    except PV.FailClosed as e:
        status = str(e)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip()
    except Exception:
        commit = None
    rc = {'schema': 'resolved_config/rev36a', 'context': 'bc_generation', 'status': status,
          'engine': args.engine, 'placebo': args.placebo, 'variants': list(args.variants), 'commit': commit,
          'launch_command': 'python ' + ' '.join(sys.argv), 'panel_hash': p_hash,
          'obs_dim_per_variant': arm_dims, 'weight_decay': float(wd), 'score_temperature': float(args.tau_s),
          'data_manifest': json.load(open('config/data_manifest_rev36a.json'))}
    PV.emit_resolved_config(rc, os.path.join(root, 'resolved_config.json'))
    print(f'resolved_config.json emitted (status={status!r}) -> {root}')
    if status != 'validated':
        raise SystemExit(2)

    results = {}
    for v in args.variants:
        bc_path, diag = run_bc_for_variant(panel, v, os.path.join(root, v), device=device,
                                           weight_decay=wd, score_temperature=args.tau_s)
        results[v] = [bc_path, diag, bc_only_val(panel, v, bc_path, device, args.tau_s), 'uniform']

    # §7.2 pre-registered fallback: if macro_raw still ruins, rebuild from none's accepted clone with
    # the 4 macro input connections zero-initialized (behaviorally identical to none -> no ruin).
    if 'macro_raw' in results and results['macro_raw'][2]['ruined'] and 'none' in results:
        print('macro_raw RUINS under the uniform protocol -> applying §7.2 fallback (none-clone base, macro inputs zero-init)')
        bc_path = macro_raw_from_none(results['none'][0], os.path.join(root, 'macro_raw'),
                                      obs_dim_macro=results['macro_raw'][1]['obs_dim'],
                                      score_temperature=args.tau_s, device=device)
        val = bc_only_val(panel, 'macro_raw', bc_path, device, args.tau_s)
        none_exp = results['none'][2]['val_mean_exposure']
        identical = abs(val['val_mean_exposure'] - none_exp) < 1e-3   # verify BC-time identity to none
        results['macro_raw'] = [bc_path, {**results['macro_raw'][1], 'fallback': 'none_clone_zero_macro',
                                          'matches_none_exposure': bool(identical)}, val, 'fallback']

    for v, (bc_path, diag, val, path) in results.items():
        arm_key = ('placebo_' + args.placebo) if args.placebo else v
        json.dump(dict(diag=diag, bc_only_val=val, resolution=path,
                       panel_hash=p_hash, obs_dim=arm_dims[v], arm=arm_key),   # R14 invariant fields (WO-5 source)
                  open(os.path.join(root, v, 'bc_metric.json'), 'w'), indent=2, default=float)
        print(f"  {v:10s} [{path:8s}] levRMSE={diag['leverage_rmse']:.3f} tail_rmse={diag.get('train_tail_lev_rmse', float('nan')):.3f} "
              f"| BC-only val Sharpe={val['Sharpe']:.3f} exposure={val['val_mean_exposure']:.2f} ruined={val['ruined']}")
    print(f'\nsaved BC actors + metrics + resolved_config -> {root}  (weight_decay={wd:g})')


if __name__ == '__main__':
    main()
