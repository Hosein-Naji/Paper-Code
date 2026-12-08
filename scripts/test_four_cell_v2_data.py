#!/usr/bin/env python
"""Focused, performance-blind validation for the isolated four_cell_v2 data layer."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from scripts.build_four_cell_v2_data import materialize  # noqa: E402
from src.four_cell_v2_data import (  # noqa: E402
    _parse_dated_block,
    load_bundle,
    load_calendar,
    load_config,
    load_factors,
    load_panel,
    normalized_wealth_index,
    parse_factor_archive,
    parse_industry_archive,
    percent_to_decimal,
    sha256_file,
    verify_data_manifest,
)


PASSED: list[str] = []


def check(label: str, condition: bool) -> None:
    if not bool(condition):
        raise AssertionError(label)
    PASSED.append(label)
    print("PASS", label)


def main() -> None:
    config = load_config()
    raw_root = ROOT / config["paths"]["raw_root"]
    artifact_root = ROOT / config["paths"]["artifact_root"]
    manifest = verify_data_manifest()

    check("manifest schema and isolated namespace", manifest["namespace"] == "four_cell_v2")
    check("manifest verifies all frozen v2 files", len(manifest["files"]) == 13)
    for source_id, source in config["sources"].items():
        archive = raw_root / source["archive_filename"]
        check(f"raw checksum: {source_id}", sha256_file(archive) == source["archive_sha256"])

    expected = list(config["industry_columns"]["expected_source_order"])
    industry, industry_meta = parse_industry_archive(
        raw_root / config["sources"]["industries_daily"]["archive_filename"],
        config["sources"]["industries_daily"],
        expected,
    )
    factors_pct, _ = parse_factor_archive(
        raw_root / config["sources"]["factors_daily"]["archive_filename"],
        config["sources"]["factors_daily"],
    )
    check(
        "VW section identified by documented label",
        industry_meta["vw"]["section_label"] == "Average Value Weighted Returns -- Daily",
    )
    check(
        "EW section identified by documented label",
        industry_meta["ew"]["section_label"] == "Average Equal Weighted Returns -- Daily",
    )
    check("VW and EW sections occur at distinct source locations", industry_meta["vw"]["section_label_line_index_zero_based"] != industry_meta["ew"]["section_label_line_index_zero_based"])
    check("expected 12-industry source set", industry["vw"].columns.tolist() == expected and len(expected) == 12)
    check("VW/EW source columns identical", industry["vw"].columns.tolist() == industry["ew"].columns.tolist())

    synthetic, synthetic_meta = _parse_dated_block(
        [",NoDur", "20000103,-99.99", "END"], 0, ["NoDur"], [-99.99, -999.0]
    )
    check("official missing-value code recognized and rejected", synthetic.isna().iloc[0, 0] and synthetic_meta["missing_code_observations"] == 1)

    vw_simple = load_panel("vw", "simple")
    vw_log = load_panel("vw", "log")
    ew_simple = load_panel("ew", "simple")
    ew_log = load_panel("ew", "log")
    factors = load_factors()
    calendar = load_calendar()
    first_date = vw_simple.index[0]
    source_value = industry["vw"].loc[first_date, expected[0]]
    check("percent-to-decimal conversion exactly once", vw_simple.loc[first_date, expected[0]] == source_value / 100.0)
    direct_conversion = percent_to_decimal(industry["vw"].loc[[first_date]], 100.0)
    check("conversion utility produces canonical first row", np.array_equal(direct_conversion.to_numpy(), vw_simple.loc[[first_date]].to_numpy()))
    check("VW simple-return domain greater than -1", np.all(vw_simple.to_numpy() > -1.0))
    check("EW simple-return domain greater than -1", np.all(ew_simple.to_numpy() > -1.0))
    check("VW simple/log round trip", np.allclose(np.expm1(vw_log), vw_simple, rtol=0.0, atol=2e-16))
    check("EW simple/log round trip", np.allclose(np.expm1(ew_log), ew_simple, rtol=0.0, atol=2e-16))

    for name, frame in (("VW", vw_simple), ("EW", ew_simple), ("factors", factors), ("calendar", calendar)):
        check(f"{name} dates sorted", frame.index.is_monotonic_increasing)
        check(f"{name} dates duplicate-free", not frame.index.has_duplicates)
    check("no missing VW primary observations", not vw_simple.isna().any().any())
    check("no missing EW robustness observations", not ew_simple.isna().any().any())
    check("no missing aligned factor observations", not factors.isna().any().any())
    check("VW/EW industry names identical", vw_simple.columns.tolist() == ew_simple.columns.tolist() == expected)
    check("VW/EW date grids identical", vw_simple.index.equals(ew_simple.index))
    check("industry/factor/calendar grids identical", vw_simple.index.equals(factors.index) and vw_simple.index.equals(calendar.index))

    raw_factor_decimal = percent_to_decimal(factors_pct.loc[vw_simple.index], 100.0)
    expected_market = raw_factor_decimal["Mkt-RF"] + raw_factor_decimal["RF"]
    check("Mkt-RF plus RF reconstructs broad-market total return", np.array_equal(expected_market.to_numpy(), factors["market_total_return"].to_numpy()))
    check("canonical market components reconstruct exactly", np.array_equal((factors["market_excess_return"] + factors["risk_free_return"]).to_numpy(), factors["market_total_return"].to_numpy()))

    partition_names = list(config["partitions"])
    membership = np.column_stack([calendar["partition"].eq(name).to_numpy() for name in partition_names])
    check("each date belongs to exactly one partition", np.all(membership.sum(axis=1) == 1))
    for name, bounds in config["partitions"].items():
        dates = calendar.index[calendar["partition"] == name]
        check(f"{name} actual dates within exact bounds", dates.min() >= pd.Timestamp(bounds["start"]) and dates.max() <= pd.Timestamp(bounds["end"]))
    check("exact partition row counts", manifest["partition_row_counts"] == {"train": 5796, "validation": 1258, "evaluation": 1760, "descriptive_2026h1": 123})
    check("partition week identifiers prevent boundary leakage", all(calendar.loc[calendar["partition"] == name, "partition_week_id"].str.startswith(name + ":").all() for name in partition_names))
    check("known ISO boundary weeks are isolated", manifest["calendar_diagnostics"]["week_ids_split_by_partition_boundaries"] == ["2014-W01", "2019-W01", "2026-W01"])

    isolation = manifest["evaluation_isolation"]
    check("no training-derived transformations use evaluation data", isolation["training_derived_transformations"] == [] and not any(isolation[key] for key in ("evaluation_used_for_fitting", "evaluation_used_for_scaling", "evaluation_used_for_imputation", "evaluation_used_for_validation", "evaluation_used_for_quality_threshold_selection")))
    train_bundle = load_bundle("vw", "train")
    evaluation_bundle = load_bundle("vw", "evaluation")
    check("loader keeps train and evaluation mutually exclusive", train_bundle["simple_returns"].index.max() < evaluation_bundle["simple_returns"].index.min() and train_bundle["simple_returns"].index.intersection(evaluation_bundle["simple_returns"].index).empty)

    for weighting, simple in (("vw", vw_simple), ("ew", ew_simple)):
        wealth = pd.read_parquet(artifact_root / config["outputs"][f"{weighting}_wealth_index"])
        expected_wealth = normalized_wealth_index(simple)
        check(f"{weighting.upper()} wealth begins at one", np.array_equal(wealth.iloc[0].to_numpy(), np.ones(12)))
        check(f"{weighting.upper()} wealth matches normalized cumulative returns", np.allclose(wealth, expected_wealth, rtol=0.0, atol=1e-13))

    check("source calendars have no coverage differences", all(value == 0 for value in manifest["alignment"]["pairwise_source_date_differences_full_history"].values()))
    check("2026H1 complete through June 30", manifest["source_coverage"]["industries_vw"]["last_date"] == "2026-06-30" and manifest["partitions"]["descriptive_2026h1"]["last_trading_date"] == "2026-06-30")

    for relative_path, expected_hash in config["historical_integrity_baseline_sha256"].items():
        check(f"historical hash unchanged: {relative_path}", sha256_file(ROOT / relative_path) == expected_hash)

    with tempfile.TemporaryDirectory(prefix="four_cell_v2_rebuild_a_") as first_tmp, tempfile.TemporaryDirectory(prefix="four_cell_v2_rebuild_b_") as second_tmp:
        first_manifest = materialize(output_root_override=first_tmp)
        second_manifest = materialize(output_root_override=second_tmp)
        for output_id, filename in config["outputs"].items():
            first_hash = sha256_file(Path(first_tmp) / filename)
            second_hash = sha256_file(Path(second_tmp) / filename)
            production_hash = manifest["artifact_inventory"][output_id]["sha256"]
            check(f"deterministic rebuild: {output_id}", first_hash == second_hash == production_hash)
        check("temporary rebuild preserves identical partition metadata", first_manifest["partitions"] == second_manifest["partitions"] == manifest["partitions"])

    serialized_manifest = json.dumps(manifest).casefold()
    check("no portfolio-performance outcomes in data manifest", not any(term in serialized_manifest for term in ('"sharpe"', '"sortino"', '"calmar"', '"h1"', '"h2"', '"h3"', '"h4"')))
    print(f"ALL FOUR_CELL_V2 DATA TESTS PASSED ({len(PASSED)} checks)")


if __name__ == "__main__":
    main()
