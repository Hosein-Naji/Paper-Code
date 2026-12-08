#!/usr/bin/env python
"""Standalone, interruption-safe, idempotent SAC sweep runner (REVISION_PLAN.md Phase 4.4).

Imports the extracted package in src/ (single source of truth), builds the master panel once,
then runs train_single_seed for each (variant, seed). Each cell is resumable and writes an atomic
DONE marker -- safe to Ctrl-C and re-run with no loss / no duplication.

    python scripts/run_sweep.py --smoke         # tiny gate run: 3 variants x 1 seed
    python scripts/run_sweep.py                 # legacy arms: variants x config sweep.seeds x 150k
    python scripts/run_sweep.py --arm sizer --variants soft --seeds 1 2

  Rev 3.6 SLEEVE arm -- config `sweep.seeds` is the SUPERSEDED 10-seed escalation ladder, and
  config.yaml is frozen inside the data manifest (md5 8ca55afd) so it cannot be corrected without a
  re-freeze. The pre-registered 20 seeds (METHODOLOGY §4.4, PREREG §0/§5) MUST therefore be passed
  explicitly, together with a FRESH --out-root (this runner SKIPS any cell that already has a DONE
  marker, so launching into an occupied root silently trains nothing):

    python scripts/run_sweep.py --arm sleeves --engine slv1 --algo sac \
        --variants soft hard none macro_raw --seeds 1 2 3 ... 20 \
        --out-root outputs/sweep_rev36/slv1/sac \
        --fixed-alpha 0.003 --alpha-mode fixed --log-std-max -1.0
    python scripts/run_sweep.py --regime-engine daily   # v5/EXPLORATORY: daily HMM regime engine
                                                         # (4.4; informed by the v4 test-period
                                                         # result -- confirmatory ONLY on the
                                                         # 3.1 holdout extension, see DESIGN_v4.md)
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows OpenMP DLL clash workaround
import argparse
import datetime as _dt
import json
import sys

import torch  # noqa: F401  (import before numpy/pandas on this machine)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.rl.panel import build_master_panel, max_contemporaneous_corr   # noqa: E402
from src.rl.train import run_experiment              # noqa: E402
from src.rl import provenance as PV                  # noqa: E402  (Phase 0.2 / WO-1)
from src.config import (ARM, REGIME_ENGINE, SWEEP_OUT_ROOT, SWEEP_OUT_ROOT_SIZER,   # noqa: E402
                        SWEEP_OUT_ROOT_SIZER_DAILY, SWEEP_OUT_ROOT_FP, SLEEVE_LEVERAGE_MAX,
                        FIXED_ALPHA, ALPHA_MODE, LOG_STD_MAX_SCORE, LOG_STD_MAX_LEV, TARGET_ENTROPY,
                        REWARD_BASELINE, FP_SCORE_TEMPERATURE, WORST_FOLD_FLOOR, EXPOSURE_FLOOR)

LEAK_TOL = 0.15  # max allowed |corr| of any observed feature with the same-day return


def _phase02_checks(args, panel, seeds, kw, out_root, bc_init_dir, log):
    """Phase 0.2 (WO-1 + addendum) fail-closed startup provenance for the SLEEVE arm ONLY -- legacy arms
    untouched. Resolves panel_hash + per-arm obs_dim, runs ALL FIVE checks (data-manifest, arm-count,
    obs-dim, BC==training panel-hash, sleeve L_max), then ALWAYS emits resolved_config.json with a
    `status` field (validated | failed:<assert>) BEFORE any training work, and aborts if not validated."""
    import subprocess
    from src.rl.sleeve_env import SleevePortfolioEnv
    log("Phase 0.2: fail-closed provenance checks (sleeve arm) ...")
    p_hash = PV.arm_panel_hash(panel)
    arm_dims = {v: int(SleevePortfolioEnv(panel, 'train', v, seed=0).obs_dim) for v in args.variants}
    expected_arms = 1 if args.placebo else len(PV.SLEEVE_REAL_ARMS)   # item 2: FROZEN source, not the launch
    ls_score = args.log_std_max_score if args.log_std_max_score is not None else args.log_std_max
    ls_lev = args.log_std_max_lev if args.log_std_max_lev is not None else args.log_std_max
    cli_vals = {'fixed_alpha': args.fixed_alpha, 'alpha_mode': args.alpha_mode, 'log_std_max_score': ls_score,
                'log_std_max_lev': ls_lev, 'target_entropy': args.target_entropy,
                'reward_baseline': args.reward_baseline, 'score_temperature': args.tau_s,
                'r1_oversample': args.r1_oversample}
    cfg_defaults = {'fixed_alpha': (FIXED_ALPHA, 'config.yaml'), 'alpha_mode': (ALPHA_MODE, 'config.yaml'),
                    'log_std_max_score': (LOG_STD_MAX_SCORE, 'config.yaml'), 'log_std_max_lev': (LOG_STD_MAX_LEV, 'config.yaml'),
                    'target_entropy': (TARGET_ENTROPY, 'config.yaml'), 'reward_baseline': (REWARD_BASELINE, 'config.yaml'),
                    'score_temperature': (FP_SCORE_TEMPERATURE, 'config.yaml'), 'r1_oversample': (1.0, 'code_default')}
    eff = PV.resolve_training_params(cli_vals, cfg_defaults, arm=None)   # item 1: annotate ALL (always present)
    _rt = lambda k: 'cli' if getattr(args, k) is not None else ('smoke_default' if args.smoke else 'code_default')
    for _k in ('total_timesteps', 'learning_starts', 'checkpoint_interval', 'log_interval', 'val_interval'):
        eff[_k] = {'value': kw.get(_k), 'source': _rt(_k)}
    status = "validated"
    try:
        PV.check_data_manifest()
        log("  data-manifest: OK (all files match the frozen manifest)")
        PV.assert_arm_count(args.variants, expected_arms)
        log(f"  arm-count: {len(args.variants)} == expected {expected_arms} (frozen SLEEVE_REAL_ARMS): OK")
        PV.resolve_training_params(cli_vals, cfg_defaults, args.arm)   # item 1 + §8 fail-closed
        log("  training-params: every Rev-3.6 constant explicitly resolved (no inherited legacy default): OK")
        for v in args.variants:
            arm_key = ("placebo_" + args.placebo) if args.placebo else v
            PV.assert_obs_dim(arm_key, arm_dims[v])
            bcm = os.path.join(bc_init_dir or "", v, "bc_metric.json")
            bch = PV.assert_bc_panel_hash(arm_key, bcm, p_hash, allow_missing=args.allow_missing_bc_hash)
            _ph = "BC==train OK" if bch else "PENDING (opt-in --allow-missing-bc-hash)"
            log(f"  {v}: obs_dim={arm_dims[v]} OK; panel-hash {_ph}")
        PV.assert_sleeve_l_max(SLEEVE_LEVERAGE_MAX)   # Rev 3.6 = 1.0; hard-fail at 2.0/3.0 (gates until WO-3)
        log(f"  sleeve_leverage_max={SLEEVE_LEVERAGE_MAX}: OK")
    except PV.FailClosed as e:
        status = str(e)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        commit = None
    rc = {"schema": "resolved_config/rev36a", "context": "sweep", "status": status,
          "arm": args.arm, "algo": args.algo, "engine": args.engine, "placebo": args.placebo,
          "variants": list(args.variants), "expected_arm_count": expected_arms,
          "expected_arm_count_source": "provenance.SLEEVE_REAL_ARMS (frozen)", "seeds": seeds,
          "commit": commit, "launch_command": "python " + " ".join(sys.argv), "effective_params": eff,
          "panel_hash": p_hash, "obs_dim_per_variant": arm_dims,
          "sleeve_leverage_max": float(SLEEVE_LEVERAGE_MAX),
          "selection": {"metric": "fold_mean_logwealth",
                        "rule": "best.pt = argmax walk-forward calendar-year fold-mean val log-wealth among ELIGIBLE checkpoints",
                        "eligibility": "mean_leverage >= exposure_floor AND worst_fold_logwealth > log(worst_fold_floor) (train.py::_checkpoint_eligible)",
                        "worst_fold_floor": float(WORST_FOLD_FLOOR), "exposure_floor": float(EXPOSURE_FLOOR),
                        "source": "Rev 3.4 §2.4 eligibility + v3 non-deploying<5% guard (DESIGN_REVISION.md:19); config.py; -> constants artifact at WO-8"},
          "r4b_baseline": {"sigma_star": 0.0123852485,
                           "sigma_star_def": "std of TRAIN book daily log returns (log1p(book_ret), ddof=1) -- SAME series as sigma_hat (baselines.py::calibrate_sigma_star)",
                           "sigma_hat": "book_vol21 = 21d rolling std of log1p(book_ret), lagged 1 trading day",
                           "book_definition": "book_ret = equal-weight over AVAILABLE ASSETS (sleeve_panel.py:101). This is EW-over-assets, DISTINCT from Panel A's L=1 EW-over-SLEEVES benchmark -- legitimately different books; stated so they are not assumed identical.",
                           "return_convention": "sigma* AND sigma_hat both on LOG returns (log1p(book_ret)); no log-vs-simple mismatch",
                           "traded_vs_reference_vol_ratio": {"EW_sleeve_over_EW_asset_train": 0.9814, "note": "b_t targets EW-asset vol; the traded 6-sleeve L=1 book is 1.9% less volatile -> b_t targets the traded book to within ~2%, immaterial (methods disclosure)"},
                           "b_clip": [0.05, 0.95], "L_max_target": 1.0,
                           "source": "DESIGN_V6_AMENDMENT_Rev3.6_FINAL §2 (consumed by the R4-B residual head)"},
          "data_manifest": json.load(open("config/data_manifest_rev36a.json"))}
    PV.emit_resolved_config(rc, os.path.join(out_root, "resolved_config.json"))
    log(f"  resolved_config.json emitted (status={status!r}) -> {os.path.join(out_root, 'resolved_config.json')}")
    if status != "validated":
        raise SystemExit(2)
    log("  Phase 0.2: all checks PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny gate run (short steps, 1 seed) for the pipeline + exposure gate")
    ap.add_argument("--allow-missing-bc-hash", action="store_true",
                    help="Phase 0.2 addendum: permit an absent BC panel_hash (default HARD-FAIL). "
                         "The pilot and sweep must NEVER pass this flag.")
    ap.add_argument("--arm", choices=["sizer", "full", "full_portfolio", "sleeves"], default=ARM,
                    help="v6 sleeves (DESIGN_V6_SLV1), FP-1 full_portfolio, v4/v5 sizer, or v3 full arm")
    ap.add_argument("--algo", choices=["sac", "ppo", "td3"], default="sac",
                    help="FP-1 co-equal optimizer (DESIGN_FP1.md §6); sac|ppo|td3")
    ap.add_argument("--regime-engine", choices=["weekly", "daily"], default=REGIME_ENGINE,
                    help="'daily' (FP-1 primary, DESIGN_FP1.md §5) or 'weekly' (disclosed contrast)")
    ap.add_argument("--engine", choices=["slv1", "gauss"], default="slv1",
                    help="v6 sleeve regime engine: slv1 (studentt_K3+macro primary) | gauss (runner-up)")
    ap.add_argument("--bc-init-dir", default=None,
                    help="v6 §7.2: dir with <variant>/bc_actor.pt BC warm starts (default outputs/bc_sleeves/<engine>)")
    ap.add_argument("--variants", nargs="+", default=["soft", "hard", "none"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out-root", default=None)
    # Iteration-2 (run_log_fp1.md 2026-07-06): per-run entropy-temperature overrides
    ap.add_argument("--alpha-mode", choices=["fixed", "auto"], default=None,
                    help="override config sac.alpha_mode for this run")
    ap.add_argument("--fixed-alpha", type=float, default=None,
                    help="override config sac.fixed_alpha (used when alpha mode is fixed)")
    ap.add_argument("--target-entropy", type=float, default=None,
                    help="override auto-mode target entropy (default: -dim(A) = -113)")
    # Iteration-3: per-head actor log_std upper cap (--log-std-max sets BOTH heads; per-head flags win)
    ap.add_argument("--log-std-max", type=float, default=None,
                    help="Iteration-3: set BOTH the score-head and leverage-head log_std upper cap")
    ap.add_argument("--log-std-max-score", type=float, default=None,
                    help="Iteration-3: score-head log_std cap (the book-churn lever); overrides --log-std-max")
    ap.add_argument("--log-std-max-lev", type=float, default=None,
                    help="Iteration-3: leverage-head log_std cap; overrides --log-std-max")
    ap.add_argument("--reward-baseline", choices=["none", "ew"], default=None,
                    help="Iteration-4: 'ew' = benchmark-relative TRAINING reward (eval untouched)")
    ap.add_argument("--tau-s", type=float, default=None,
                    help="Iteration-4: score temperature tau_s (softmax(s/tau_s)); >1 flattens the book")
    ap.add_argument("--placebo", choices=["hard", "soft"], default=None,
                    help="Iteration-5b: block-shuffle the chosen variant's regime block (marginals/"
                         "dwell preserved, return-alignment destroyed). Use with --variants hard|soft.")
    ap.add_argument("--r1-oversample", type=float, default=None,
                    help="Rev 3.4 R1: stress-transition replay oversampling weight (sleeve arm; e.g. 4.0; "
                         "escalation 6.0). Default off -> uniform sampler (bit-identical).")
    ap.add_argument("--total-timesteps", type=int, default=None)
    ap.add_argument("--learning-starts", type=int, default=None)
    ap.add_argument("--checkpoint-interval", type=int, default=None)
    ap.add_argument("--log-interval", type=int, default=None)
    ap.add_argument("--val-interval", type=int, default=None)
    args = ap.parse_args()

    if args.arm == "sleeves":
        _sub = f"_placebo_{args.placebo}" if args.placebo else ""
        arm_default_root = os.path.join("outputs", f"sweep_v6{_sub}", args.engine, args.algo)
    elif args.arm == "full_portfolio" and args.placebo:
        arm_default_root = os.path.join("outputs", f"sweep_fp1_placebo_{args.placebo}", args.algo)
    elif args.arm == "full_portfolio":
        arm_default_root = os.path.join(SWEEP_OUT_ROOT_FP, args.algo)
    elif args.arm == "sizer" and args.regime_engine == "daily":
        arm_default_root = SWEEP_OUT_ROOT_SIZER_DAILY
    elif args.arm == "sizer":
        arm_default_root = SWEEP_OUT_ROOT_SIZER
    else:
        arm_default_root = SWEEP_OUT_ROOT
    if args.smoke:
        _eng = args.engine if args.arm == "sleeves" else args.regime_engine
        out_root = args.out_root or os.path.join("outputs", f"smoke_{args.arm}_{_eng}_{args.algo}")
        kw = dict(total_timesteps=args.total_timesteps or 6000,
                  learning_starts=args.learning_starts or 200,
                  checkpoint_interval=args.checkpoint_interval or 2000,
                  log_interval=args.log_interval or 200,
                  val_interval=args.val_interval or 2000)
        seeds = args.seeds or [1]
    else:
        out_root = args.out_root or arm_default_root
        kw = {k: v for k, v in dict(
            total_timesteps=args.total_timesteps, learning_starts=args.learning_starts,
            checkpoint_interval=args.checkpoint_interval, log_interval=args.log_interval,
            val_interval=args.val_interval).items() if v is not None}
        seeds = args.seeds

    # Phase 0.2 (WO-1 + addendum item 4): resolve CLI overrides into kw. For the SLEEVE arm do it BEFORE
    # the START line so START logs the COMPLETE effective config (the R1-w attestation-hole fix). LEGACY
    # arms keep the ORIGINAL order (resolution AFTER the leak gate, below) -> legacy launch byte-identical.
    ls_score = args.log_std_max_score if args.log_std_max_score is not None else args.log_std_max
    ls_lev = args.log_std_max_lev if args.log_std_max_lev is not None else args.log_std_max
    _cli_kw = dict(alpha_mode=args.alpha_mode, fixed_alpha=args.fixed_alpha, target_entropy=args.target_entropy,
                   log_std_max_score=ls_score, log_std_max_lev=ls_lev, reward_baseline=args.reward_baseline,
                   score_temperature=args.tau_s, r1_oversample=args.r1_oversample)
    if args.arm == "sleeves":
        for k, v in _cli_kw.items():
            if v is not None:
                kw[k] = v
        kw.setdefault("r1_oversample", 1.0)   # persist the effective default (R1 off) so it is attestable

    os.makedirs(out_root, exist_ok=True)
    sweep_log = os.path.join(out_root, "sweep.log")

    def log(msg):
        line = f"{_dt.datetime.now().isoformat(timespec='seconds')}  {msg}"
        print(line)
        with open(sweep_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"START arm={args.arm} algo={args.algo} regime_engine={args.regime_engine} smoke={args.smoke} "
        f"variants={args.variants} seeds={seeds} out_root={out_root} kw={kw}")
    log("building panel ...")
    if args.arm == "sleeves":
        from src.rl.sleeve_panel import build_sleeve_panel, sleeve_leak_probe
        panel = build_sleeve_panel(engine_tag=args.engine, placebo=args.placebo)
        leak = sleeve_leak_probe(panel)
    else:
        panel = build_master_panel(regime_engine=args.regime_engine,
                                   fp_features=(args.arm == "full_portfolio"),
                                   placebo=args.placebo)
        leak = max_contemporaneous_corr(panel)
    log(f"panel built: {len(panel['dates'])} days; train={len(panel['train_idx'])} "
        f"val={len(panel['val_idx'])} test={len(panel['test_idx'])}")

    # --- pre-flight LEAK GATE: refuse to train on a panel that reveals the same-day return ---
    log(f"leak gate: max |corr(observed feature, same-day return)| = {leak:.3f} (tol {LEAK_TOL})")
    if leak >= LEAK_TOL:
        log("ABORT: look-ahead leakage detected in the panel -- not training. Fix before re-running.")
        raise SystemExit(2)

    if args.arm != "sleeves":                      # legacy: resolve CLI overrides at the ORIGINAL position
        for k, v in _cli_kw.items():               # (after the leak gate) -> legacy launch byte-identical
            if v is not None:
                kw[k] = v

    bc_init_dir = None
    if args.arm == "sleeves":
        _bcsub = args.engine + (f"_placebo_{args.placebo}" if args.placebo else "")
        bc_init_dir = args.bc_init_dir or os.path.join("outputs", "bc_sleeves", _bcsub)
        log(f"BC warm-start dir: {bc_init_dir} (per-variant <variant>/bc_actor.pt if present)")
        _phase02_checks(args, panel, seeds, kw, out_root, bc_init_dir, log)   # WO-1: fail-closed before training
    summary = run_experiment(panel, variants=tuple(args.variants), seeds=seeds, out_root=out_root,
                             arm=args.arm, algo=args.algo, bc_init_dir=bc_init_dir, **kw)

    _exp_thr = 0.25 if args.arm == "sleeves" else 0.05   # v6 §9 raises the exposure gate to 25%
    log(f"=== T-gate readout (exposure >= {_exp_thr:.0%} AND val Sharpe > 0 on val) ===")
    for variant in args.variants:
        for sd in (seeds or []):
            mp = os.path.join(out_root, f"{variant}_seed{sd}", "metric.json")
            if os.path.exists(mp):
                m = json.load(open(mp))
                exp_ = m.get('val_mean_exposure', float('nan'))
                shp_ = m.get('best_sharpe', float('nan'))
                gate = "PASS" if (exp_ >= _exp_thr and shp_ > 0) else "fail"
                log(f"  {variant} seed{sd}: val_exposure={exp_:.3f} "
                    f"best_val_sharpe={shp_:.3f}  T-gate={gate}")
    json.dump(summary, open(os.path.join(out_root, "summary.json"), "w"), indent=2)
    log(f"DONE. summary -> {os.path.join(out_root, 'summary.json')}")


if __name__ == "__main__":
    main()
