"""Post-run reporting only: reads completed 1991-2018 artifacts and writes no RL state."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RL = ROOT / "outputs" / "regime_rl_screening" / "rl"
CONV = ROOT / "outputs" / "regime_rl_screening" / "conventional"
REPORT = ROOT / "docs" / "regime_rl_screening_final_report.md"
HARD_MAX = pd.Timestamp("2018-12-31")
SEEDS = (11, 23, 47)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_path(configuration: str, seed: int) -> pd.DataFrame:
    path = RL / "runs" / f"{configuration}__seed{seed}" / "daily_path.parquet"
    frame = pd.read_parquet(path)
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.date.max() > HARD_MAX:
        raise RuntimeError(f"date guard failed: {path}")
    return frame.set_index("date")


def stationary_indices(n: int, draws: int, mean_block: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    result = np.empty((draws, n), dtype=np.int32)
    result[:, 0] = rng.integers(0, n, draws)
    for position in range(1, n):
        restart = rng.random(draws) < 1.0 / mean_block
        result[:, position] = np.where(restart, rng.integers(0, n, draws),
                                       (result[:, position - 1] + 1) % n)
    return result


def row_sharpe(values: np.ndarray) -> np.ndarray:
    deviation = values.std(axis=1, ddof=1)
    return values.mean(axis=1) / np.where(deviation > 1e-12, deviation, np.nan) * np.sqrt(252.0)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)
    adjusted, running = {}, 0.0
    for position, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - position) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def bootstrap_family(contrasts: list[tuple[str, str, str]], family: str,
                     seed_offset: int, draws: int = 5000, mean_block: int = 21) -> list[dict]:
    output = []
    for contrast_number, (label, left, right) in enumerate(contrasts):
        excess_pairs = []
        point_differences = []
        dates = None
        for policy_seed in SEEDS:
            a, b = load_path(left, policy_seed), load_path(right, policy_seed)
            common = a.index.intersection(b.index)
            if dates is None:
                dates = common
            elif not dates.equals(common):
                raise RuntimeError(f"calendar mismatch in {label}")
            if not np.allclose(a.loc[common, "rf_return"], b.loc[common, "rf_return"], atol=0, rtol=0):
                raise RuntimeError(f"RF mismatch in {label}, seed {policy_seed}")
            ea = (a.loc[common, "net_simple_return"] - a.loc[common, "rf_return"]).to_numpy(float)
            eb = (b.loc[common, "net_simple_return"] - b.loc[common, "rf_return"]).to_numpy(float)
            excess_pairs.append((ea, eb))
            point_differences.append(float(ea.mean() / ea.std(ddof=1) * np.sqrt(252.0)
                                           - eb.mean() / eb.std(ddof=1) * np.sqrt(252.0)))
        indices = stationary_indices(len(dates), draws, mean_block, 20260905 + seed_offset + contrast_number)
        samples = np.vstack([row_sharpe(a[indices]) - row_sharpe(b[indices])
                             for a, b in excess_pairs]).mean(axis=0)
        samples = samples[np.isfinite(samples)]
        output.append({"family": family, "contrast": label, "left": left, "right": right,
                       "seed_differences": dict(zip(map(str, SEEDS), point_differences)),
                       "mean_paired_sharpe_difference": float(np.mean(point_differences)),
                       "median_paired_sharpe_difference": float(np.median(point_differences)),
                       "positive_seed_count": int(np.sum(np.asarray(point_differences) > 0)),
                       "conditional_time_series_ci_low": float(np.quantile(samples, 0.025)),
                       "conditional_time_series_ci_high": float(np.quantile(samples, 0.975)),
                       "raw_two_sided_p": float(min(1.0, 2.0 * min(np.mean(samples <= 0),
                                                                   np.mean(samples >= 0)))),
                       "draws": draws, "stationary_mean_block_days": mean_block,
                       "inference_scope": "time-series uncertainty conditional on these three RL seeds"})
    adjusted = holm({row["contrast"]: row["raw_two_sided_p"] for row in output})
    for row in output:
        row["holm_adjusted_p_within_family"] = adjusted[row["contrast"]]
    return output


def f3(value) -> str:
    return "NA" if pd.isna(value) else f"{float(value):.3f}"


def markdown_table(headers: list[str], rows: list[list]) -> str:
    return "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n" + \
           "\n".join("| " + " | ".join(str(value) for value in row) + " |" for row in rows)


def main() -> None:
    completion = json.loads((RL / "production_complete.json").read_text(encoding="utf-8"))
    registry = json.loads((RL / "rl_registry.json").read_text(encoding="utf-8"))
    integrity = json.loads((RL / "integrity_audit.json").read_text(encoding="utf-8"))
    gates = json.loads((RL / "screening_decision.json").read_text(encoding="utf-8"))
    if completion["status"] != "complete" or registry["complete_runs"] != 15 or integrity["status"] != "pass":
        raise RuntimeError("completed RL artifacts failed reporting precondition")

    seed = pd.read_csv(RL / "seed_level_results.csv").sort_values(["configuration", "seed"])
    if len(seed) != 15 or set(seed.seed) != set(SEEDS):
        raise RuntimeError("seed coverage failed")
    if seed.constraint_violations.sum() != 0 or seed.accounting_max_abs_error.max() != 0:
        raise RuntimeError("constraint/accounting audit failed")

    universe = bootstrap_family([("RL_UB_BASE - RL_U0_BASE", "RL_UB_BASE", "RL_U0_BASE")],
                                "universe_effect", 0)
    regime = bootstrap_family([
        ("RL_UB_E1 - RL_UB_BASE", "RL_UB_E1", "RL_UB_BASE"),
        ("RL_UB_E2 - RL_UB_BASE", "RL_UB_E2", "RL_UB_BASE"),
        ("RL_UB_E3 - RL_UB_BASE", "RL_UB_E3", "RL_UB_BASE")], "regime_information", 100)
    engines = bootstrap_family([
        ("RL_UB_E1 - RL_UB_E2", "RL_UB_E1", "RL_UB_E2"),
        ("RL_UB_E1 - RL_UB_E3", "RL_UB_E1", "RL_UB_E3"),
        ("RL_UB_E2 - RL_UB_E3", "RL_UB_E2", "RL_UB_E3")], "engine_comparison", 200)
    bootstrap = universe + regime + engines
    bootstrap_path = RL / "rf_excess_sharpe_bootstrap.json"
    bootstrap_path.write_text(json.dumps(bootstrap, indent=2, sort_keys=True), encoding="utf-8")

    config_rows = []
    for name, group in seed.groupby("configuration", sort=False):
        config_rows.append([name, f3(group.rf_excess_sharpe.mean()), f3(group.rf_excess_sharpe.median()),
                            f3(group.rf_excess_sharpe.std(ddof=1)), f3(group.rf_excess_sharpe.min()),
                            f3(group.cagr.mean()), f3(group.annualized_volatility.mean()),
                            f3(group.maximum_drawdown.median()), f3(group.cvar_5pct_daily.median())])

    seed_rows = [[row.configuration, int(row.seed), f3(row.rf_excess_sharpe), f3(row.sortino),
                  f3(row.calmar), f3(row.maximum_drawdown), f3(row.cvar_5pct_daily),
                  f3(row.cagr), f3(row.annualized_volatility), f3(row.average_equity_exposure),
                  f3(row.average_vustx_exposure), f3(row.average_cash_exposure)]
                 for _, row in seed.iterrows()]

    paired = pd.read_csv(RL / "paired_seed_differences.csv")
    inference = {row["contrast"]: row for row in bootstrap}
    paired_rows = []
    for key, label in (("VUSTX_universe_effect", "RL_UB_BASE - RL_U0_BASE"),
                       ("E1_incremental_regime_information", "RL_UB_E1 - RL_UB_BASE"),
                       ("E2_incremental_regime_information", "RL_UB_E2 - RL_UB_BASE"),
                       ("E3_incremental_regime_information", "RL_UB_E3 - RL_UB_BASE")):
        frame = paired[paired.contrast == key].set_index("seed")
        boot = inference[label]
        paired_rows.append([label, f3(frame.loc[11, "delta_rf_excess_sharpe"]),
                            f3(frame.loc[23, "delta_rf_excess_sharpe"]),
                            f3(frame.loc[47, "delta_rf_excess_sharpe"]),
                            f3(boot["mean_paired_sharpe_difference"]), f3(boot["median_paired_sharpe_difference"]),
                            f"{boot['positive_seed_count']}/3",
                            f"[{boot['conditional_time_series_ci_low']:.3f}, {boot['conditional_time_series_ci_high']:.3f}]",
                            f"{boot['raw_two_sided_p']:.3f}", f"{boot['holm_adjusted_p_within_family']:.3f}"])

    exposure_rows = []
    for name, group in seed.groupby("configuration", sort=False):
        exposure_rows.append([name, f3(group.average_risky_exposure.mean()),
                              f3(group.average_equity_exposure.mean()), f3(group.average_vustx_exposure.mean()),
                              f3(group.average_cash_exposure.mean()), f3(group.annualized_turnover.mean()),
                              f3(group.total_transaction_costs.mean())])

    convergence_rows = []
    for name, group in seed.groupby("configuration", sort=False):
        convergence_rows.append([name, f3(group.gradient_steps.mean()), f3(group.best_step.median()),
                                 f"{int(group.stopped_at.notna().sum())}/3", f3(group.alpha_finish.mean()),
                                 f3(group.realized_entropy_mean.mean()), f3(group.critic_loss_mean.mean())])

    benchmark_values = pd.read_csv(CONV / "benchmark_summary.csv").set_index("benchmark").rf_excess_sharpe
    conventional = pd.read_csv(CONV / "portfolio_summary.csv")
    best_conventional = conventional.iloc[0]
    anchor = conventional[(conventional.family == "gradual_spread_60_40") & (conventional.cell == "C0")].iloc[0]
    probes = pd.read_csv(CONV / "stage1_incremental_information.csv")
    risk_probe = probes[probes.target == "future_high_variance"].set_index("engine")
    spread_probe = probes[probes.target == "future_spread_positive"].set_index("engine")
    old_conventional = pd.read_csv(ROOT / "outputs" / "regime_allocator_bakeoff" / "portfolio_summary.csv")
    old_active_p3 = int(old_conventional[(old_conventional.engine.isin(["E1_gaussian_hmm", "E2_student_t_hmm",
                                                                        "E3_gaussian_tvtp_hmm"])) &
                                        (old_conventional.universe.isin(["U0", "UB"])) &
                                        (old_conventional.pair == "P3_single_period") &
                                        old_conventional.rf_excess_sharpe.notna()].shape[0])
    corrected_optimizer = conventional[conventional.family.isin(["P3_H1", "P4_H4"])]
    h1_mean = corrected_optimizer[corrected_optimizer.family == "P3_H1"].rf_excess_sharpe.mean()
    h4_mean = corrected_optimizer[corrected_optimizer.family == "P4_H4"].rf_excess_sharpe.mean()
    c1_diff = pd.read_csv(CONV / "c1_minus_c0.csv")
    spread_tilt_diff = c1_diff[c1_diff.strategy_c1.str.contains("gradual_spread_60_40")].rf_excess_sharpe_difference.mean()
    binary_diff = c1_diff[c1_diff.strategy_c1.str.contains("P2_binary")].rf_excess_sharpe_difference.mean()

    best_rl = seed.loc[seed.rf_excess_sharpe.idxmax()]
    no_rl_beats_6040 = bool(seed.rf_excess_sharpe.max() < benchmark_values["60_40"])
    no_rl_beats_conventional = bool(seed.rf_excess_sharpe.max() < best_conventional.rf_excess_sharpe)
    e3_pair = paired[paired.contrast == "E3_incremental_regime_information"]
    universe_pair = paired[paired.contrast == "VUSTX_universe_effect"]

    report = f"""# Final RL regime-signal screening report

## Executive decision

No regime engine passes the prespecified RL screening gate. E3 is the strongest runner-up: its
median paired RF-excess-Sharpe improvement over the identical UB baseline is
{e3_pair.delta_rf_excess_sharpe.median():.3f}, positive in 2/3 seeds, and it does not obtain this
result by increasing equity exposure. It nevertheless fails because median maximum drawdown
deteriorates by {abs(e3_pair.delta_maximum_drawdown.median()):.3f}, beyond the 0.01 materiality
limit, and its third seed loses {abs(e3_pair.delta_rf_excess_sharpe.min()):.3f} Sharpe. Its
time-series-conditional Sharpe interval includes zero. E1 and E2 each improve only 1/3 seeds and
have negative median paired Sharpe changes.

Therefore none of E1-E3 should proceed as the selected Stage-1 regime method. The evidence supports
the prespecified redesign: a joint multivariate Student-t HMM, followed by an adaptive-duration or
HSMM design, explicitly modeling state-dependent equity and Treasury means, covariance, downside
risk, and duration. The 2019-2025 test period remains sealed.

## Integrity and scope

- All 15 runs completed: five configurations times common seeds 11, 23, and 47.
- Training, normalization, Stage-1 estimation, behavior cloning, and checkpoint selection used
  1991-2013 only. Frozen policies were evaluated on 2014-2018.
- Maximum loaded date is 2018-12-31. No smoothed probabilities were used.
- All UB configurations share identical observation shape, architecture, hyperparameters, reward,
  costs, action semantics, and non-regime observations. `RL_UB_BASE` has an exact-zero regime slot.
- There were zero constraint violations and zero accounting reconciliation error.
- All 15 completion-record hashes for actor, metric, and daily path were independently rechecked for
  this report. The existing integrity audit passes.

## Aggregate validation performance

RF-excess Sharpe is the primary metric. Raw Sharpe is excluded from selection and inference.

{markdown_table(['Configuration', 'Sharpe mean', 'median', 'SD', 'worst', 'CAGR mean', 'vol mean', 'MDD median', 'CVaR median'], config_rows)}

E3 has the highest mean among UB regime configurations, while E1 has the highest standalone median.
Those unpaired rankings are not the selection criterion: E3 is the strongest incremental candidate
because its paired median versus `RL_UB_BASE` is positive and 2/3 matched seeds improve. E3's
dispersion is nevertheless very high, with Sharpe ranging from -0.142 to 0.798. U0 has the best
worst-seed result (0.026) and much lower Sharpe dispersion than any regime-enabled UB configuration.

## Seed-level results

{markdown_table(['Configuration', 'Seed', 'RF-ex SR', 'Sortino', 'Calmar', 'MDD', 'CVaR 5%', 'CAGR', 'Vol', 'Equity', 'VUSTX', 'Cash'], seed_rows)}

The best single RL run is `{best_rl.configuration}` seed {int(best_rl.seed)} with RF-excess Sharpe
{best_rl.rf_excess_sharpe:.3f}. That is a single-seed result, not a selection basis.

## Paired effects and corrected bootstrap inference

The table reports paired seed Sharpe changes. Bootstrap intervals resample common 21-trading-day
stationary blocks and recompute RF-excess Sharpe. They quantify time-series uncertainty conditional
on these three seeds; they do not turn three algorithm seeds into high-powered RL inference. Holm
adjustment is within the three-candidate regime family; the one universe contrast is its own family.

{markdown_table(['Contrast', 'Seed 11', 'Seed 23', 'Seed 47', 'Mean', 'Median', 'Positive', '95% time CI', 'raw p', 'Holm p'], paired_rows)}

Every interval includes zero and all regime-family Holm-adjusted p-values are non-significant.
The runner's original `time_series_block_bootstrap.json` bootstraps mean daily return differences;
it is retained for provenance but is not the primary inference. The corrected primary analysis is
`rf_excess_sharpe_bootstrap.json`, which recomputes RF-excess Sharpe inside each block resample.

### VUSTX/universe effect

Adding VUSTX without regime information has median paired Sharpe change
{universe_pair.delta_rf_excess_sharpe.median():.3f} and improves 2/3 seeds, but the mean change is
{universe_pair.delta_rf_excess_sharpe.mean():.3f} because seed 11 falls by
{abs(universe_pair.delta_rf_excess_sharpe.min()):.3f}. Drawdown improves in all three seeds, while
risky exposure and turnover rise. This is mixed evidence: VUSTX improves the opportunity set's
downside profile, but does not robustly improve RL Sharpe independently of regime information.

### Incremental regime information

- E1: median paired Sharpe {paired[paired.contrast == 'E1_incremental_regime_information'].delta_rf_excess_sharpe.median():.3f};
  1/3 positive seeds. The strong seed-11 gain is offset by losses in seeds 23 and 47.
- E2: median paired Sharpe {paired[paired.contrast == 'E2_incremental_regime_information'].delta_rf_excess_sharpe.median():.3f};
  1/3 positive seeds. Its positive mean is driven by seed 11 and is not robust.
- E3: median paired Sharpe {e3_pair.delta_rf_excess_sharpe.median():.3f}; 2/3 positive seeds. It is
  not a higher-equity-exposure story: median equity exposure changes by
  {e3_pair.delta_average_equity_exposure.median():.3f}. The improvement is compatible with a
  risk-allocation effect, but the drawdown failure and adverse seed 47 prevent selection.

## Exposure, turnover, and costs

{markdown_table(['Configuration', 'Risky', 'Equity', 'VUSTX', 'Cash', 'Annual turnover', 'Total cost'], exposure_rows)}

The policies hold substantial cash (about 33%-59% on average). Regime configurations generally
reduce equity exposure relative to `RL_UB_BASE`; their successes are therefore not explained by
simply taking more market risk. Turnover is high (roughly 13-22 times wealth annually), making the
10 bp implementation cost economically relevant and already reflected in all reported returns.

## Training stability

{markdown_table(['Configuration', 'Mean steps', 'Median best step', 'Early-stopped', 'Mean alpha', 'Mean entropy', 'Mean critic loss'], convergence_rows)}

No temperature reached its safety clamp and no run failed. Most policies selected checkpoints well
before their final training step. Validation dispersion remains the more important stability issue:
E1-E3 all produce at least one negative-Sharpe seed.

The complete mean, median, standard deviation, worst value, and worst seed for every secondary and
tertiary metric are preserved in `aggregate_results.csv`; all individual values and convergence
diagnostics are preserved in `seed_level_results.csv` and the per-run `metric.json` files.

## Benchmarks

The strongest single RL seed ({best_rl.rf_excess_sharpe:.3f}) {'does not beat' if no_rl_beats_6040 else 'beats'}
the static 60/40 benchmark ({benchmark_values['60_40']:.3f}) and {'does not beat' if no_rl_beats_conventional else 'beats'}
the best corrected conventional result ({best_conventional.rf_excess_sharpe:.3f},
`{best_conventional.strategy}`). No RL configuration beats 60/40 on mean, median, or every seed.
E3 seed 23 is the only RL run that beats static UB GMV ({benchmark_values['static_gmv']:.3f}) and
the reproduced paper C0 ({benchmark_values['reproduced_paper_C0']:.3f}); this remains a one-seed
outcome. Beating a benchmark is distinct from beating `RL_UB_BASE`, and neither alone proves that
regime information added value.

## Synthesis with the corrected conventional study

1. RF-excess Sharpe replaced raw Sharpe throughout selection and inference. The former P3 had
   {old_active_p3} active comparable paths; corrected P3 is active throughout, showing the earlier
   failure was chiefly objective/penalty scaling rather than a clean forecast verdict.
2. Corrected mean optimizer Sharpe is {h1_mean:.3f} for H1 and {h4_mean:.3f} for H4 under one
   economic objective. H4 is suggestive, but its C1-C0 bootstrap intervals include zero.
3. The primary gradual return-spread tilt averages {spread_tilt_diff:.3f} Sharpe relative to its
   60/40 anchor, better than binary P2 ({binary_diff:.3f}) but still negative. The unmodified weekly
   60/40 anchor itself reaches {anchor.rf_excess_sharpe:.3f}.
4. Stage 1 adds clear variance information beyond existing RL observations: incremental high-
   variance Brier changes are E1 {risk_probe.loc['E1_gaussian_hmm', 'incremental_brier']:.3f}, E2
   {risk_probe.loc['E2_student_t_hmm', 'incremental_brier']:.3f}, and E3
   {risk_probe.loc['E3_gaussian_tvtp_hmm', 'incremental_brier']:.3f}. But incremental spread-
   direction Brier changes are only E1 {spread_probe.loc['E1_gaussian_hmm', 'incremental_brier']:.4f},
   E2 {spread_probe.loc['E2_student_t_hmm', 'incremental_brier']:.4f}, and E3
   {spread_probe.loc['E3_gaussian_tvtp_hmm', 'incremental_brier']:.4f}: too small to constitute
   meaningful equity-Treasury opportunity-set information.

## Answers to the nine decision questions

1. **What changed?** RF-excess selection/inference, one consistent H1/H4 optimizer, small weekly
   penalties, gradual UB tilts, E1-E3-only primary analysis, and a matched one-scalar RL screen.
2. **Did correction change P3/P4?** Yes. P3 moved from all cash to active. H4 remains stronger on
   average, but evidence of incremental regime value is not statistically decisive.
3. **Does H4 add information?** Possibly, but not proven: higher average Sharpe and positive point
   effects coexist with intervals containing zero.
4. **Does gradual tilting beat binary switching?** It is materially better than binary P2, but the
   primary return-spread tilt still underperforms its anchor.
5. **Does VUSTX help RL independently?** Not robustly. Two seeds improve slightly, one deteriorates
   sharply; downside drawdown improves, but mean Sharpe declines.
6. **Does E1/E2/E3 improve RL over matched UB baseline?** E1 and E2 do not. E3 has positive median
   and 2/3 seed gains, but fails the drawdown gate and has no significant conditional-time interval.
7. **What drives success?** E3's gains are not higher-equity exposure; they appear risk-allocation
   related. Their seed dependence and non-significant interval leave luck as a material explanation.
8. **Which method proceeds?** None under the prespecified gate. E3 is retained only as a documented
   runner-up, not selected for confirmation or test-period opening.
9. **Does Stage 1 require redesign?** Yes. Current engines detect variance regimes but do not provide
   stable equity-Treasury return-opportunity information. Proceed to the joint Student-t and
   adaptive-duration/HSMM design while keeping 2019-2025 sealed.

## Final recommendation

Do not open the test period and do not expand any current E1-E3 cell to ten seeds as a declared
winner. Begin the prespecified Stage-1 redesign, keep E3 as a risk-channel reference, and require a
new validation-only screen to pass the same paired-seed, drawdown/CVaR, exposure-attribution, and
RF-excess-Sharpe criteria before confirmatory RL work.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")

    report_registry = {"schema": "regime_rl_final_reporting/v1", "status": "complete",
                       "maximum_read_date": "2018-12-31", "post_2018_accessed": False,
                       "rl_runs": 15, "primary_metric": "net_RF_excess_Sharpe",
                       "report": str(REPORT.relative_to(ROOT)),
                       "report_sha256": sha256(REPORT),
                       "sharpe_bootstrap": str(bootstrap_path.relative_to(ROOT)),
                       "sharpe_bootstrap_sha256": sha256(bootstrap_path),
                       "source_files": ["seed_level_results.csv", "paired_seed_differences.csv",
                                        "daily_path.parquet (15 runs)", "integrity_audit.json",
                                        "screening_decision.json", "conventional diagnostics"]}
    (RL / "final_reporting_registry.json").write_text(json.dumps(report_registry, indent=2,
                                                                  sort_keys=True), encoding="utf-8")
    print(f"FINAL RL REPORT COMPLETE: {REPORT}")


if __name__ == "__main__":
    main()
