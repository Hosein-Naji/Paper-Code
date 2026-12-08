"""Pre-registered post-run analysis for the four-arm RL information experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.stage1_lock_rl_information_test.information_runtime import ARMS, build_locked_panel, validate_locks

OUT = ROOT / "outputs" / "stage1_lock_rl_information_test"
RUNS = OUT / "rl_runs"
RESULTS = OUT / "rl_analysis"
SEEDS = (11, 23, 47)
CONTRASTS = {
    "PRIMARY_TOTAL_REGIME": ("R1_REGIME", "R0_BASE"),
    "RAW_INFORMATION": ("R0_RAW", "R0_BASE"),
    "CONDITIONAL_REPRESENTATION": ("R1_BOTH", "R0_RAW"),
    "COMPRESSION": ("R1_REGIME", "R0_RAW"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")


def metric_array(r: np.ndarray, rf: np.ndarray) -> dict:
    excess = r - rf; log = np.log1p(r); years = len(r) / 252
    wealth = np.exp(np.cumsum(log)); peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    dd = wealth / peak - 1; q = np.quantile(r, 0.05)
    ddev = np.sqrt(np.mean(np.square(np.minimum(excess, 0)))) * np.sqrt(252)
    return {"risk_free_excess_sharpe": float(excess.mean() / excess.std(ddof=1) * np.sqrt(252)),
            "sortino": float(excess.mean() * 252 / ddev), "cagr": float(np.exp(log.sum() / years) - 1),
            "annualized_return": float(r.mean() * 252), "annualized_volatility": float(r.std(ddof=1) * np.sqrt(252)),
            "maximum_drawdown": float(dd.min()), "cvar_5pct": float(r[r <= q].mean()),
            "downside_deviation": float(ddev)}


def stationary_indices(n: int, draws: int, mean_block: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed); out = np.empty((draws, n), np.int32)
    out[:, 0] = rng.integers(0, n, draws); p = 1 / mean_block
    for t in range(1, n):
        restart = rng.random(draws) < p
        out[:, t] = np.where(restart, rng.integers(0, n, draws), (out[:, t-1] + 1) % n)
    return out


def completed_runs(allow_partial: bool):
    found = {}; errors = []
    for arm in ARMS:
        for seed in SEEDS:
            run = RUNS / f"{arm}__seed{seed}"; complete_path = run / "run_complete.json"
            if not complete_path.exists():
                errors.append(f"missing {run.name}"); continue
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            files = {"actor_sha256": "best_actor.pt", "metric_sha256": "metric.json",
                     "daily_path_sha256": "daily_path.parquet", "weekly_actions_sha256": "weekly_actions.parquet",
                     "z_sensitivity_sha256": "z_sensitivity.parquet",
                     "checkpoint_validation_metrics_sha256": "checkpoint_validation_metrics.csv"}
            if complete.get("status") != "complete" or any(
                    not (run / name).exists() or complete.get(key) != digest(run / name)
                    for key, name in files.items()):
                errors.append(f"integrity failure {run.name}"); continue
            found[(arm, seed)] = run
    if errors and not allow_partial:
        raise RuntimeError("Incomplete four-arm comparison; rerun with launcher --resume. " + "; ".join(errors))
    return found, errors


def bootstrap_contrast(paths: dict, a: str, b: str, draws=5000) -> dict:
    pairs = []
    for seed in SEEDS:
        da, db = paths[(a, seed)], paths[(b, seed)]
        j = da.set_index("date")[["net_return", "risk_free_return"]].join(
            db.set_index("date")[["net_return"]], how="inner", rsuffix="_b")
        pairs.append(j)
    n = len(pairs[0]); idx = stationary_indices(n, draws, 21, 20260905)
    vals = np.empty((draws, len(pairs)))
    for s, j in enumerate(pairs):
        ea = j.net_return.to_numpy() - j.risk_free_return.to_numpy()
        eb = j.net_return_b.to_numpy() - j.risk_free_return.to_numpy()
        xa, xb = ea[idx], eb[idx]
        vals[:, s] = xa.mean(axis=1) / xa.std(axis=1, ddof=1) * np.sqrt(252) - \
                     xb.mean(axis=1) / xb.std(axis=1, ddof=1) * np.sqrt(252)
    pooled = vals.mean(axis=1)
    point = np.mean([metric_array(j.net_return.to_numpy(), j.risk_free_return.to_numpy())["risk_free_excess_sharpe"] -
                     metric_array(j.net_return_b.to_numpy(), j.risk_free_return.to_numpy())["risk_free_excess_sharpe"]
                     for j in pairs])
    return {"point_mean_paired_seed_sharpe_difference": float(point),
            "ci_low": float(np.quantile(pooled, 0.025)), "ci_high": float(np.quantile(pooled, 0.975)),
            "raw_two_sided_p": float(min(1.0, 2 * min(np.mean(pooled <= 0), np.mean(pooled >= 0)))),
            "draws": draws, "mean_block_days": 21, "common_time_resampling_across_seeds": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    checked = validate_locks(); panel = build_locked_panel()
    found, errors = completed_runs(args.allow_partial)
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics_rows, paths, actions = [], {}, {}
    for (arm, seed), run in found.items():
        metric = json.loads((run / "metric.json").read_text(encoding="utf-8"))
        metrics_rows.append(metric)
        daily = pd.read_parquet(run / "daily_path.parquet"); daily["date"] = pd.to_datetime(daily.date)
        weekly = pd.read_parquet(run / "weekly_actions.parquet")
        weekly["signal_date"] = pd.to_datetime(weekly.signal_date); weekly["execution_date"] = pd.to_datetime(weekly.execution_date)
        if daily.date.max() > pd.Timestamp("2018-12-31") or weekly.execution_date.max() > pd.Timestamp("2018-12-31"):
            raise ValueError("post-2018 row detected")
        paths[(arm, seed)], actions[(arm, seed)] = daily, weekly
    seed_level = pd.DataFrame(metrics_rows)
    seed_level.to_csv(RESULTS / "seed_level_results.csv", index=False)
    numeric = [c for c in seed_level.select_dtypes("number") if c not in ("seed", "gradient_steps", "best_step")]
    aggregate = seed_level.groupby("arm")[numeric].agg(["mean", "median", "std", "min", "max"])
    aggregate.columns = [f"{a}_{b}" for a, b in aggregate.columns]
    aggregate.reset_index().to_csv(RESULTS / "pooled_results.csv", index=False)

    contrast_rows, daily_rows, action_rows = [], [], []
    if len(found) == 12:
        for name, (a, b) in CONTRASTS.items():
            for seed in SEEDS:
                ma = seed_level[(seed_level.arm == a) & (seed_level.seed == seed)].iloc[0]
                mb = seed_level[(seed_level.arm == b) & (seed_level.seed == seed)].iloc[0]
                contrast_rows.append({"contrast": name, "seed": seed, **{
                    f"delta_{m}": float(ma[m] - mb[m]) for m in numeric}})
                j = paths[(a, seed)].set_index("date").join(paths[(b, seed)].set_index("date"), lsuffix="_a", rsuffix="_b")
                for date, row in j.iterrows():
                    daily_rows.append({"contrast": name, "seed": seed, "date": date,
                                       "net_return_difference": row.net_return_a - row.net_return_b,
                                       "gross_return_difference": row.gross_return_a - row.gross_return_b,
                                       "cost_difference": row.transaction_cost_a - row.transaction_cost_b})
                wa, wb = actions[(a, seed)].set_index("signal_date"), actions[(b, seed)].set_index("signal_date")
                common = wa.index.intersection(wb.index)
                cols = [f"effective_weight_{s}" for s in panel["sleeves"]]
                dist = np.abs(wa.loc[common, cols].to_numpy() - wb.loc[common, cols].to_numpy()).sum(axis=1)
                for i, date in enumerate(common):
                    action_rows.append({"contrast": name, "seed": seed, "signal_date": date,
                                        "effective_action_L1": dist[i],
                                        "vustx_weight_difference": wa.loc[date, "effective_weight_VUSTX"] - wb.loc[date, "effective_weight_VUSTX"],
                                        "cash_weight_difference": wa.loc[date, "cash_weight"] - wb.loc[date, "cash_weight"]})
        # Seed-level interaction from its two constituent contrasts.
        cr = pd.DataFrame(contrast_rows)
        for seed in SEEDS:
            x = cr[(cr.seed == seed)].set_index("contrast")
            row = {"contrast": "INTERACTION", "seed": seed}
            for m in numeric:
                row[f"delta_{m}"] = float(x.loc["CONDITIONAL_REPRESENTATION", f"delta_{m}"] -
                                           x.loc["PRIMARY_TOTAL_REGIME", f"delta_{m}"])
            contrast_rows.append(row)
        pd.DataFrame(contrast_rows).to_csv(RESULTS / "paired_seed_contrasts.csv", index=False)
        pd.DataFrame(daily_rows).to_csv(RESULTS / "paired_daily_differences.csv", index=False)
        pd.DataFrame(action_rows).to_csv(RESULTS / "paired_weekly_action_differences.csv", index=False)
        write_json(RESULTS / "paired_block_bootstrap.json", {
            name: bootstrap_contrast(paths, a, b) for name, (a, b) in CONTRASTS.items()})

    conditional_rows, response_rows, sensitivity_rows, checkpoint_rows = [], [], [], []
    for (arm, seed), run in found.items():
        w = actions[(arm, seed)].copy()
        w["z_bin"] = pd.qcut(w.z_t, 5, labels=False, duplicates="drop")
        for zbin, g in w.groupby("z_bin"):
            conditional_rows.append({"arm": arm, "seed": seed, "z_bin": int(zbin), "n": len(g),
                                     "mean_z": g.z_t.mean(), "mean_vustx": g.effective_weight_VUSTX.mean(),
                                     "mean_cash": g.cash_weight.mean(), "mean_exposure": g.exposure.mean(),
                                     "mean_hhi": np.square(g[[f"effective_weight_{s}" for s in panel["sleeves"]]]).sum(axis=1).mean()})
        dz = w.z_t.diff().abs(); large = dz >= dz.quantile(0.90)
        for i in np.flatnonzero(large.to_numpy()):
            if i == 0:
                continue
            response_rows.append({"arm": arm, "seed": seed, "signal_date": w.signal_date.iloc[i],
                                  "delta_z": w.z_t.iloc[i] - w.z_t.iloc[i-1],
                                  "delta_vustx": w.effective_weight_VUSTX.iloc[i] - w.effective_weight_VUSTX.iloc[i-1],
                                  "delta_cash": w.cash_weight.iloc[i] - w.cash_weight.iloc[i-1],
                                  "effective_action_L1": np.abs(w.loc[i, [f"effective_weight_{s}" for s in panel["sleeves"]]].to_numpy(float) -
                                                                  w.loc[i-1, [f"effective_weight_{s}" for s in panel["sleeves"]]].to_numpy(float)).sum()})
        sens = pd.read_parquet(run / "z_sensitivity.parquet")
        sensitivity_rows.append({"arm": arm, "seed": seed,
                                 "mean_effective_L1_actual_minus_zero_z": sens.effective_weight_L1_actual_minus_z_zero.mean(),
                                 "mean_abs_exposure_effect": sens.exposure_actual_minus_z_zero.abs().mean(),
                                 "mean_signed_vustx_effect": sens.vustx_actual_minus_z_zero.mean(),
                                 "nonzero_fraction": float((sens.effective_weight_L1_actual_minus_z_zero > 1e-8).mean())})
        cp = pd.read_csv(run / "checkpoint_validation_metrics.csv")
        cp.insert(0, "seed", seed); cp.insert(0, "arm", arm); checkpoint_rows.extend(cp.to_dict("records"))
    pd.DataFrame(conditional_rows).to_csv(RESULTS / "conditional_allocation_by_z.csv", index=False)
    pd.DataFrame(response_rows).to_csv(RESULTS / "large_z_change_response.csv", index=False)
    pd.DataFrame(sensitivity_rows).to_csv(RESULTS / "z_use_diagnostics.csv", index=False)
    pd.DataFrame(checkpoint_rows).to_csv(RESULTS / "checkpoint_stability.csv", index=False)

    status = "complete" if len(found) == 12 else "partial"
    report = ["# RL information experiment analysis", "", f"Status: **{status}**.", ""]
    if status == "complete":
        cr = pd.DataFrame(contrast_rows)
        report += ["## Pre-registered contrasts", "",
                   "The primary contrast is R1_REGIME minus R0_BASE. Raw-information, conditional-representation, compression, and interaction contrasts retain their frozen meanings.", "",
                   "| Contrast | Mean paired Sharpe change | Positive seeds |", "|---|---:|---:|"]
        for name in list(CONTRASTS) + ["INTERACTION"]:
            g = cr[cr.contrast == name]
            report.append(f"| {name} | {g.delta_risk_free_excess_sharpe.mean():.4f} | {(g.delta_risk_free_excess_sharpe > 0).sum()}/3 |")
        report += ["", "Full risk, cost, allocation, z-response, checkpoint-stability, and block-bootstrap evidence is saved beside this report."]
    else:
        report += ["Analysis was explicitly marked partial. Missing or invalid jobs:", ""] + [f"- {x}" for x in errors]
    (RESULTS / "rl_information_test_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    files = [p for p in RESULTS.iterdir() if p.is_file()]
    write_json(RESULTS / "analysis_manifest.json", {"schema": "rl_information_analysis_manifest/v1",
               "status": status, "lock_sha256": checked["lock_sha256"], "panel_signature": panel["signature"],
               "maximum_loaded_date": "2018-12-31", "complete_runs": len(found),
               "files": {p.name: digest(p) for p in files}})
    print(f"RL information analysis {status}: {len(found)}/12 runs")


if __name__ == "__main__":
    main()
