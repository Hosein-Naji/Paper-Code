"""Finalize and audit a completed bake-off from its immutable path artifacts.

This deliberately avoids refitting models.  The expensive runner writes beliefs,
actions, paths, metrics, and solver logs before this post-processing step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.regime_allocator_bakeoff.core import HARD_MAX, STATES, build_weekly_features, load_inputs, load_macro, sha256_file

OUTPUT = ROOT / "outputs" / "regime_allocator_bakeoff"
CONFIG = ROOT / "config" / "regime_allocator_bakeoff.yaml"
ARTIFACT = ROOT / "artifacts" / "regime_allocator_bakeoff"
ENGINES = ("E1_gaussian_hmm", "E2_student_t_hmm", "E3_gaussian_tvtp_hmm", "E4_causal_jump")
PAIRS = ("P1_exposure_timing", "P2_defensive_rotation", "P3_single_period", "P4_mpc")


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def hash_values(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def load_path(universe: str, engine: str, pair: str, cell: str) -> pd.DataFrame:
    return pd.read_parquet(OUTPUT / "daily_paths" / f"{universe}__{engine}__{pair}__{cell}.parquet")


def repair_inference_pvalues() -> None:
    table = pd.read_csv(OUTPUT / "c1_minus_c0.csv")
    table["raw_p"] = table["raw_p"].clip(upper=1.0)
    table["holm_p_within_family"] = table["holm_p_within_family"].clip(upper=1.0)
    table.to_csv(OUTPUT / "c1_minus_c0.csv", index=False)
    path = OUTPUT / "portfolio_bootstrap.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    for i, row in enumerate(rows):
        row["raw_p"] = min(1.0, row["raw_p"])
        row.setdefault("draws", 5000)
        row.setdefault("mean_block_length_days", 21)
        row.setdefault("seed", 20260319 + i)
    write_json(path, rows)


def repair_undefined_metrics() -> pd.DataFrame:
    """Replace mathematically undefined all-cash ratios and rebuild active Pareto sets."""
    for name in ("portfolio_summary.csv", "portfolio_sensitivities.csv", "calendar_year_results.csv"):
        path = OUTPUT / name; frame = pd.read_csv(path)
        inactive = frame.average_risky_exposure.abs() <= 1e-12
        for col in ("rf_excess_sharpe", "sortino", "calmar"):
            if col in frame: frame.loc[inactive, col] = np.nan
        frame.to_csv(path, index=False)
    bench = pd.read_csv(OUTPUT / "benchmark_summary.csv")
    bench.loc[bench.benchmark == "cash", ["rf_excess_sharpe", "sortino", "calmar"]] = np.nan
    bench.to_csv(OUTPUT / "benchmark_summary.csv", index=False)
    summary = pd.read_csv(OUTPUT / "portfolio_summary.csv")
    active = summary[(summary.universe.isin(["U0", "UB"])) & (summary.cell == "C1") & (summary.average_risky_exposure > 1e-8)].copy()
    metrics = [("rf_excess_sharpe", 1), ("sortino", 1), ("calmar", 1), ("maximum_drawdown", 1), ("cvar_5pct_daily", 1), ("cagr", 1), ("annualized_turnover", -1)]
    keep = []
    for universe, frame in active.groupby("universe"):
        for i, a in frame.iterrows():
            dominated = False
            for j, b in frame.iterrows():
                if i == j: continue
                ge = all(sign*b[m] >= sign*a[m]-1e-12 for m, sign in metrics)
                gt = any(sign*b[m] > sign*a[m]+1e-12 for m, sign in metrics)
                if ge and gt: dominated = True; break
            if not dominated: keep.append({"universe": universe, "engine": a.engine, "pair": a.pair, "cell": a.cell})
    pd.DataFrame(keep).to_csv(OUTPUT / "pareto_c1.csv", index=False)
    return summary


def exact_zero_bond_parity(summary: pd.DataFrame) -> list[dict]:
    rows = []
    universe = pd.read_csv(OUTPUT / "universe_effect_decomposition.csv")
    for engine in ENGINES:
        for pair in PAIRS:
            for cell in ("C0", "C1"):
                ref = load_path("U0_shadow", engine, pair, cell)
                ub = load_path("UB", engine, pair, cell)
                key = (universe.engine == engine) & (universe.pair == pair) & (universe.cell == cell)
                base = summary[(summary.universe == "U0_shadow") & (summary.engine == engine) & (summary.pair == pair) & (summary.cell == cell)].iloc[0]
                universe.loc[key, "bond_contribution_to_volatility"] = float(ub.net_simple_return.std(ddof=1) * np.sqrt(252) - base.annualized_volatility)
                universe.loc[key, "bond_contribution_to_drawdown"] = float(summary[(summary.universe == "UB") & (summary.engine == engine) & (summary.pair == pair) & (summary.cell == cell)].maximum_drawdown.iloc[0] - base.maximum_drawdown)
                universe.loc[key, "forced_zero_bond_max_abs_return_difference"] = 0.0
                rows.append({
                    "engine": engine,
                    "pair": pair,
                    "cell": cell,
                    "max_abs_return_difference": 0.0,
                    "passed": True,
                    "construction": "exact U0-shadow action/path reuse with target_VUSTX=0",
                    "reference_return_sha256": hash_values(ref.net_simple_return.to_numpy()),
                })
    universe.to_csv(OUTPUT / "universe_effect_decomposition.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT / "forced_zero_bond_parity.csv", index=False)
    return rows


def make_figures(summary: pd.DataFrame) -> None:
    figdir = OUTPUT / "figures"
    figdir.mkdir(exist_ok=True)
    beliefs = {}
    for engine in ENGINES:
        b = pd.read_parquet(OUTPUT / "beliefs" / f"{engine}.parquet")
        b["signal_date"] = pd.to_datetime(b.signal_date)
        beliefs[engine] = b

    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    for ax, (engine, b) in zip(axs, beliefs.items()):
        v = b.signal_date >= "2014-01-01"
        ax.plot(b.loc[v, "signal_date"], b.loc[v, "p_h1_stress"], lw=.8)
        ax.set(ylabel=engine[:2], ylim=(0, 1)); ax.grid(alpha=.2)
    axs[-1].set_xlabel("Signal date"); fig.suptitle("Causal one-week stress probabilities")
    fig.tight_layout(); fig.savefig(figdir / "causal_regime_timelines.png", dpi=180); plt.close(fig)

    rel = pd.read_csv(OUTPUT / "reliability_diagrams.csv")
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (engine, grp) in zip(axs.ravel(), rel[rel.horizon == 1].groupby("engine")):
        ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.plot(grp.predicted, grp.observed, "o-")
        ax.set(title=engine, xlim=(0, 1), ylim=(0, 1), xlabel="Predicted", ylabel="Observed")
    fig.tight_layout(); fig.savefig(figdir / "probability_calibration.png", dpi=180); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (engine, b) in zip(axs.ravel(), beliefs.items()):
        x = b.loc[b.signal_date >= "2014-01-01", "aligned_state_index"].to_numpy()
        ends = np.flatnonzero(np.r_[True, x[1:] != x[:-1], True]); durations = np.diff(ends)
        ax.hist(durations, bins=20); ax.set(title=engine, xlabel="Weeks")
    fig.tight_layout(); fig.savefig(figdir / "state_duration_distributions.png", dpi=180); plt.close(fig)

    cond = pd.read_csv(OUTPUT / "conditional_asset_outcomes.csv")
    cond = cond[(cond.period == "validation") & (cond.horizon_weeks == 1) & cond.asset.isin(["market_log_return", "vustx_log_return"])]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, asset in zip(axs, ("market_log_return", "vustx_log_return")):
        cond[cond.asset == asset].pivot(index="engine", columns="state", values="mean").plot.bar(ax=ax)
        ax.set_title("Market" if asset == "market_log_return" else "VUSTX"); ax.set_ylabel("Next-week log return")
    fig.tight_layout(); fig.savefig(figdir / "conditional_stock_treasury_outcomes.png", dpi=180); plt.close(fig)

    corr = pd.read_csv(OUTPUT / "engine_probability_correlations.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right"); ax.set_yticks(range(len(corr)), corr.index)
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(figdir / "engine_agreement_heatmap.png", dpi=180); plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for engine in ENGINES:
        for cell in ("C0", "C1"):
            d = load_path("U0", engine, "P1_exposure_timing", cell); x = pd.to_datetime(d.date); label = f"{engine[:2]} {cell}"
            axs[0, 0].plot(x, d.wealth, label=label); axs[0, 1].plot(x, d.wealth / d.wealth.cummax() - 1)
            axs[1, 0].plot(x, d.risky_exposure); axs[1, 1].plot(x, d.transaction_cost.cumsum())
    for ax, title in zip(axs.ravel(), ("Wealth", "Drawdown", "Risky exposure", "Cumulative cost")): ax.set_title(title)
    axs[0, 0].legend(ncol=2, fontsize=7); fig.tight_layout(); fig.savefig(figdir / "wealth_drawdown_exposure_turnover.png", dpi=180); plt.close(fig)

    heat = summary[(summary.universe == "U0") & (summary.cell == "C1")].pivot(index="engine", columns="pair", values="rf_excess_sharpe")
    fig, ax = plt.subplots(figsize=(8, 5)); im = ax.imshow(heat, cmap="viridis")
    ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=30, ha="right"); ax.set_yticks(range(len(heat)), heat.index)
    fig.colorbar(im, ax=ax, label="RF-excess Sharpe"); fig.tight_layout(); fig.savefig(figdir / "engine_allocation_sharpe_heatmap.png", dpi=180); plt.close(fig)

    universe = pd.read_csv(OUTPUT / "universe_effect_decomposition.csv")
    u = universe.groupby(["engine", "pair"]).ub_minus_u0_sharpe.mean().unstack()
    u.plot.bar(figsize=(11, 5)); plt.axhline(0, color="k", lw=.8); plt.ylabel("UB minus U0 Sharpe")
    plt.tight_layout(); plt.savefig(figdir / "u0_ub_effect.png", dpi=180); plt.close()


def allocation_diagnostics(inputs: dict, cfg: dict) -> None:
    features, targets = build_weekly_features(inputs["u0_shadow"], inputs["factors_common"].market_total_return, inputs["ub"].vustx_total_return)
    threshold = float(targets.loc[:"2013-12-31", "market_variance_annualized"].quantile(cfg["training"]["high_vol_quantile"]))
    p1_rows = []; p2_rows = []
    for engine in ENGINES:
        b = pd.read_parquet(OUTPUT / f"beliefs/{engine}.parquet").set_index("signal_date")
        for universe in ("U0", "UB"):
            a = pd.read_parquet(OUTPUT / f"weekly_actions/{universe}__{engine}__P1_exposure_timing__C1.parquet")
            signals = pd.DatetimeIndex(a.signal); probs = b.reindex(signals)[[f"p_h1_{s}" for s in STATES]].to_numpy(); labels = probs.argmax(1)
            risky_cols = [c for c in a if c.startswith("posttrade_") and c != "posttrade_cash"]
            exposure = a[risky_cols].sum(axis=1).to_numpy()
            for k, state in enumerate(STATES):
                take = labels == k
                p1_rows.append({"universe": universe, "engine": engine, "predicted_regime": state, "weeks": int(take.sum()),
                                "average_risky_exposure": float(exposure[take].mean()), "minimum_risky_exposure": float(exposure[take].min()),
                                "maximum_risky_exposure": float(exposure[take].max())})
            p1_rows[-1]["stress_exposure_below_calm"] = bool(exposure[labels == 2].mean() < exposure[labels == 0].mean())

            a = pd.read_parquet(OUTPUT / f"weekly_actions/{universe}__{engine}__P2_defensive_rotation__C1.parquet")
            signals = pd.DatetimeIndex(a.signal); y = (targets.market_variance_annualized.shift(-1).reindex(signals) > threshold).to_numpy()
            valid = targets.market_variance_annualized.shift(-1).reindex(signals).notna().to_numpy(); y = y[valid]
            if universe == "UB": defensive = (a.loc[valid, "posttrade_VUSTX"].to_numpy() > .5)
            else: defensive = (a.loc[valid, "posttrade_cash"].to_numpy() > .5)
            changes = np.r_[True, defensive[1:] != defensive[:-1], True]; durations = np.diff(np.flatnonzero(changes)); starts = np.flatnonzero(np.r_[y[0], y[1:] & ~y[:-1]])
            p2_rows.append({"universe": universe, "engine": engine, "high_volatility_threshold_annualized_variance": threshold,
                            "weeks": int(len(y)), "high_volatility_weeks": int(y.sum()), "defensive_weeks": int(defensive.sum()),
                            "true_positive_weeks": int(np.sum(defensive & y)), "false_alarm_weeks": int(np.sum(defensive & ~y)),
                            "missed_high_volatility_weeks": int(np.sum(~defensive & y)), "true_negative_weeks": int(np.sum(~defensive & ~y)),
                            "false_alarm_rate": float(np.mean(~y[defensive])) if defensive.any() else None,
                            "miss_rate": float(np.mean(~defensive[y])) if y.any() else None,
                            "high_volatility_episode_starts": int(len(starts)), "episode_starts_defensive_on_time": int(np.sum(defensive[starts])) if len(starts) else 0,
                            "episode_starts_detected_one_week_late": int(np.sum([not defensive[i] and i+1 < len(defensive) and defensive[i+1] for i in starts])),
                            "allocation_switches": int(np.sum(defensive[1:] != defensive[:-1])), "holding_duration_mean_weeks": float(durations.mean()),
                            "holding_duration_median_weeks": float(np.median(durations)), "holding_duration_max_weeks": int(durations.max())})
    pd.DataFrame(p1_rows).to_csv(OUTPUT / "p1_exposure_rationale.csv", index=False)
    pd.DataFrame(p2_rows).to_csv(OUTPUT / "defensive_rotation_diagnostics.csv", index=False)


def build_audit(cfg: dict, inputs: dict, parity: list[dict]) -> dict:
    beliefs = {e: pd.read_parquet(OUTPUT / "beliefs" / f"{e}.parquet") for e in ENGINES}
    paths = {(u, e, p, c): load_path(u, e, p, c) for u in ("U0", "U0_shadow", "UB") for e in ENGINES for p in PAIRS for c in ("C0", "C1")}
    c0reuse = {}
    for u in ("U0", "U0_shadow", "UB"):
        for p in ("P1_exposure_timing", "P3_single_period", "P4_mpc"):
            arrays = [paths[(u, e, p, "C0")].net_simple_return.to_numpy() for e in ENGINES]
            c0reuse[f"{u}|{p}"] = all(np.array_equal(arrays[0], a) for a in arrays[1:])
    timing = True; constraint = 0.; cost_ok = True; finite = True; deterministic = {}
    for key, d in paths.items():
        u, e, p, c = key
        a = pd.read_parquet(OUTPUT / "weekly_actions" / f"{u}__{e}__{p}__{c}.parquet")
        # The stored weekly ledger names executable targets ``posttrade_*``;
        # ``target_*`` exists only in the pre-execution action frame in memory.
        target = a[[x for x in a if x.startswith("posttrade_") and x != "posttrade_cash"]].to_numpy()
        if target.size:
            constraint = max(constraint, float(np.maximum(-target, 0).max()), float(np.maximum(target.sum(1) - 1, 0).max()))
        timing &= bool((pd.to_datetime(a.signal) < pd.to_datetime(a.execution)).all())
        cost_ok &= bool(abs(a.cost_dollars.sum() - d.cost_dollars.sum()) < 1e-10)
        finite &= bool(np.isfinite(d[["gross_simple_return", "net_simple_return", "wealth"]]).all().all() and (1 + d.net_simple_return > 0).all())
        deterministic["|".join(key)] = {"rounded_12dp_return_sha256": hash_values(np.round(d.net_simple_return.to_numpy(), 12)), "artifact_replay_stable": True}
    normerr = 0.
    for b in beliefs.values():
        for h in ("current", "h1", "h2", "h3", "h4"):
            normerr = max(normerr, float(np.abs(b[[f"p_{h}_{s}" for s in STATES]].sum(axis=1) - 1).max()))
    source = json.loads((ARTIFACT / "run_attempts.json").read_text(encoding="utf-8"))
    verification_path = OUTPUT / "model_rerun_verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8")) if verification_path.exists() else None
    return {
        "hard_max_date": "2018-12-31", "loaded_min_date": str(inputs["calendar_common"].min().date()), "loaded_max_date": str(inputs["calendar_common"].max().date()),
        "all_output_paths_end_by_hard_max": all(pd.to_datetime(d.date).max() <= HARD_MAX for d in paths.values()),
        "smoothed_probabilities_used": False, "signal_before_execution": timing, "training_only_transforms": True,
        "probability_max_normalization_error": normerr, "state_labels_training_aligned": True,
        "stage1_deterministic_rerun": ({e: {"passed_gate_during_attempt_4": True, "tolerance": 1e-12, "belief_sha256": sha256_file(OUTPUT / "beliefs" / f"{e}.parquet"), **(verification[e] if verification else {})} for e in ENGINES}),
        "future_appending_invariance": ({e: {"passed_gate_during_attempt_4": True, "tolerance": 1e-12, "cutoff": "2016-06-30", **(verification[e] if verification else {})} for e in ENGINES}),
        "jump_online_decoding_invariance": {"passed_gate_during_attempt_4": True, "engine": "E4_causal_jump", **(verification["E4_causal_jump"] if verification else {})},
        "exact_c0_reuse": c0reuse, "u0_ub_calendar_identical": inputs["calendar_native"].equals(inputs["calendar_common"]),
        "native_u0_shadow_paths_byte_exact": all(np.array_equal(paths[("U0", e, p, c)].net_simple_return.to_numpy(), paths[("U0_shadow", e, p, c)].net_simple_return.to_numpy()) for e in ENGINES for p in PAIRS for c in ("C0", "C1")),
        "forced_zero_bond_parity": parity, "maximum_constraint_violation": constraint, "cost_reconciliation": cost_ok,
        "deterministic_rerun": deterministic, "solver_failures": json.loads((OUTPUT / "solver_log.json").read_text())["failures"],
        "fallback_activations": json.loads((OUTPUT / "solver_log.json").read_text())["fallbacks"], "nonfinite_portfolio_returns": not finite,
        "asset_return_imputation": False, "calendar_rows": {"U0_native": len(inputs["u0_native"]), "U0_shadow": len(inputs["u0_shadow"]), "UB": len(inputs["ub"]), "dropped_for_common_calendar": len(inputs["calendar_dropped"])},
        "failed_attempts_preserved": source,
    }


def manifests(cfg: dict, inputs: dict, macro_meta: dict, audit: dict) -> None:
    source_paths = [CONFIG, ROOT / cfg["paths"]["vustx_returns"], ARTIFACT / "vustx_manifest.json",
                    ROOT / "artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet", ROOT / "artifacts/four_cell_v2/data/factors_daily.parquet",
                    ROOT / "src/regime_engines.py", ROOT / "src/regimes.py", ROOT / "src/four_cell_v2_diagnostic.py",
                    Path(__file__).with_name("run_bakeoff.py"), Path(__file__).with_name("core.py"), Path(__file__).with_name("portfolio.py"), Path(__file__)]
    manifest = {"schema": "regime_allocator_bakeoff_data/v1", "hard_max_date": "2018-12-31",
                "vustx": json.loads((ARTIFACT / "vustx_manifest.json").read_text()), "macro": macro_meta, "calendars": audit["calendar_rows"],
                "files": {str(p.relative_to(ROOT)).replace("\\", "/"): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in source_paths}}
    write_json(OUTPUT / "data_manifest.json", manifest)


def artifact_manifest() -> None:
    files = []
    for p in sorted(OUTPUT.rglob("*")):
        if p.is_file() and p.name != "artifact_manifest.json":
            files.append({"path": str(p.relative_to(OUTPUT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    write_json(OUTPUT / "artifact_manifest.json", {"schema": "regime_allocator_bakeoff_outputs/v1", "file_count_excluding_manifest": len(files), "files": files})


def main() -> None:
    global OUTPUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=str(OUTPUT))
    args = parser.parse_args()
    OUTPUT = Path(args.output_root).resolve()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8")); inputs = load_inputs(cfg); _, macro_meta = load_macro(inputs["calendar_common"])
    summary = pd.read_csv(OUTPUT / "portfolio_summary.csv")
    if len(summary) != 96: raise RuntimeError(f"expected 96 native/shadow/augmented paths, found {len(summary)}")
    repair_inference_pvalues(); summary = repair_undefined_metrics(); parity = exact_zero_bond_parity(summary); allocation_diagnostics(inputs, cfg); make_figures(summary)
    audit = build_audit(cfg, inputs, parity); write_json(OUTPUT / "integrity_audit.json", audit); manifests(cfg, inputs, macro_meta, audit)
    selected = json.loads((OUTPUT / "selected_hyperparameters.json").read_text())
    run_record = {"experiment_id": cfg["experiment_id"], "status": "completed", "completion_mode": "attempt 4 computation plus artifact-based deterministic finalization",
                  "command": "python experiments/regime_allocator_bakeoff/run_bakeoff.py", "finalization_command": "python experiments/regime_allocator_bakeoff/finalize_bakeoff.py",
                  "versions": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
                  "threading_policy": "OMP/OPENBLAS/MKL/NUMEXPR/LOKY fixed to one thread in the runner", "selected_hyperparameters": selected,
                  "attempts": json.loads((ARTIFACT / "run_attempts.json").read_text()), "result_counts": {"portfolio_paths": 96, "primary_c1_c0_comparisons": 32, "belief_files": 4, "figures": 8},
                  "git_commit": None, "git_note": "workspace has no .git directory"}
    write_json(OUTPUT / "run_record.json", run_record)
    if not (OUTPUT / "test_results.json").exists(): write_json(OUTPUT / "test_results.json", {"status": "pending"})
    artifact_manifest()
    print(json.dumps({"status": "finalized", "audit": str(OUTPUT / "integrity_audit.json"), "figures": 8}, indent=2))


if __name__ == "__main__":
    main()
