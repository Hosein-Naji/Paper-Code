"""Isolated Kenneth French data layer for the four_cell_v2 experiment.

This module parses frozen official ZIP archives and loads already-materialized
artifacts.  It never reads or writes the historical four-cell data paths.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "four_cell_v2_data.yaml"
DATE_RE = re.compile(r"^\d{8}$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config.get("schema") != "four_cell_v2_data_config/v1":
        raise ValueError("unexpected four_cell_v2 data configuration schema")
    if config.get("namespace") != "four_cell_v2":
        raise ValueError("four_cell_v2 data configuration must remain isolated")
    return config


def _normalized_label(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


def _read_single_zip_member(path: Path, expected_member: str) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names != [expected_member]:
            raise ValueError(f"unexpected ZIP members in {path}: {names}")
        payload = archive.read(expected_member)
    return payload.decode("utf-8-sig").splitlines()


def _find_exact_label(lines: list[str], label: str) -> int:
    wanted = _normalized_label(label)
    matches = [i for i, line in enumerate(lines) if _normalized_label(line) == wanted]
    if len(matches) != 1:
        raise ValueError(f"expected one section label {label!r}, found {len(matches)}")
    return matches[0]


def _next_nonempty(lines: list[str], start: int) -> int:
    for index in range(start, len(lines)):
        if lines[index].strip():
            return index
    raise ValueError("no nonempty line after section label")


def _missing_code(value: float, missing_codes: Iterable[float]) -> bool:
    return any(value == float(code) for code in missing_codes)


def _parse_dated_block(
    lines: list[str], header_index: int, expected_columns: list[str], missing_codes: list[float]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    header = [part.strip() for part in next(csv.reader([lines[header_index]]))]
    if not header or header[0] != "":
        raise ValueError(f"dated block header must start with an empty date label: {header}")
    original_columns = header[1:]
    if original_columns != expected_columns:
        raise ValueError(
            "source columns changed; expected " + repr(expected_columns) + ", observed " + repr(original_columns)
        )

    dates: list[str] = []
    rows: list[list[float]] = []
    missing_by_column = {column: 0 for column in original_columns}
    started = False
    for line in lines[header_index + 1 :]:
        fields = [part.strip() for part in next(csv.reader([line]))]
        token = fields[0] if fields else ""
        if not DATE_RE.fullmatch(token):
            if started:
                break
            if not line.strip():
                continue
            raise ValueError(f"unexpected line before dated observations: {line!r}")
        started = True
        if len(fields) != len(original_columns) + 1:
            raise ValueError(f"wrong field count on {token}: {len(fields)}")
        values: list[float] = []
        for column, text_value in zip(original_columns, fields[1:]):
            try:
                value = float(text_value)
            except ValueError as exc:
                raise ValueError(f"non-numeric value for {column} on {token}: {text_value!r}") from exc
            if _missing_code(value, missing_codes):
                missing_by_column[column] += 1
                value = np.nan
            values.append(value)
        dates.append(token)
        rows.append(values)
    if not rows:
        raise ValueError("dated block contains no observations")

    index = pd.to_datetime(dates, format="%Y%m%d", errors="raise")
    frame = pd.DataFrame(rows, index=index, columns=original_columns, dtype=np.float64)
    frame.index.name = "date"
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("source dates must be sorted and duplicate-free")
    metadata = {
        "header_line_index_zero_based": int(header_index),
        "original_columns": original_columns,
        "row_count": int(len(frame)),
        "first_date": str(frame.index.min().date()),
        "last_date": str(frame.index.max().date()),
        "missing_code_observations": int(sum(missing_by_column.values())),
        "missing_code_observations_by_column": missing_by_column,
        "dates_with_missing_codes": int(frame.isna().any(axis=1).sum()),
    }
    return frame, metadata


def parse_industry_archive(path: str | Path, source_config: dict[str, Any], expected_columns: list[str]):
    path = Path(path)
    lines = _read_single_zip_member(path, source_config["archive_member"])
    missing_codes = [float(value) for value in source_config["missing_value_codes"]]
    parsed: dict[str, pd.DataFrame] = {}
    metadata: dict[str, Any] = {}
    for panel, key in (("vw", "value_weighted_section_label"), ("ew", "equal_weighted_section_label")):
        label = source_config[key]
        label_index = _find_exact_label(lines, label)
        header_index = _next_nonempty(lines, label_index + 1)
        frame, details = _parse_dated_block(lines, header_index, expected_columns, missing_codes)
        details["section_label"] = label
        details["section_label_line_index_zero_based"] = int(label_index)
        parsed[panel] = frame
        metadata[panel] = details
    if parsed["vw"].columns.tolist() != parsed["ew"].columns.tolist():
        raise ValueError("VW and EW source industry columns differ")
    return parsed, metadata


def parse_factor_archive(path: str | Path, source_config: dict[str, Any]):
    path = Path(path)
    lines = _read_single_zip_member(path, source_config["archive_member"])
    expected = list(source_config["required_source_columns"])
    candidates: list[int] = []
    for index, line in enumerate(lines):
        fields = [part.strip() for part in next(csv.reader([line]))]
        if fields and fields[0] == "" and fields[1:] == expected:
            candidates.append(index)
    if len(candidates) != 1:
        raise ValueError(f"expected one factor header, found {len(candidates)}")
    frame, metadata = _parse_dated_block(
        lines, candidates[0], expected, [float(value) for value in source_config["missing_value_codes"]]
    )
    return frame, metadata


def percent_to_decimal(frame: pd.DataFrame, divisor: float = 100.0) -> pd.DataFrame:
    if divisor != 100.0:
        raise ValueError("French percent returns must be converted with divisor 100 exactly once")
    converted = frame.astype(np.float64) / divisor
    converted.index.name = frame.index.name
    return converted


def normalized_wealth_index(simple_returns: pd.DataFrame) -> pd.DataFrame:
    gross = (1.0 + simple_returns).cumprod()
    wealth = gross.divide(gross.iloc[0], axis="columns")
    wealth.index.name = "date"
    if not np.array_equal(wealth.iloc[0].to_numpy(), np.ones(simple_returns.shape[1])):
        raise AssertionError("normalized wealth index must begin exactly at one")
    return wealth


def _assign_partitions(index: pd.DatetimeIndex, partitions: dict[str, Any]) -> pd.Series:
    assigned = pd.Series(pd.NA, index=index, dtype="string", name="partition")
    membership_count = np.zeros(len(index), dtype=np.int8)
    prior_end: pd.Timestamp | None = None
    for name, bounds in partitions.items():
        start, end = pd.Timestamp(bounds["start"]), pd.Timestamp(bounds["end"])
        if start > end:
            raise ValueError(f"invalid partition bounds for {name}")
        if prior_end is not None and start <= prior_end:
            raise ValueError("configured partitions overlap or are not strictly ordered")
        prior_end = end
        mask = (index >= start) & (index <= end)
        assigned.loc[mask] = name
        membership_count += mask.astype(np.int8)
    if not np.all(membership_count == 1) or assigned.isna().any():
        raise ValueError("every retained trading date must belong to exactly one partition")
    return assigned


def build_calendar(index: pd.DatetimeIndex, partitions: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    partition = _assign_partitions(index, partitions)
    iso = index.isocalendar()
    week_id = pd.Series(
        [f"{int(year):04d}-W{int(week):02d}" for year, week in zip(iso.year, iso.week)], index=index
    )
    calendar = pd.DataFrame(index=index)
    calendar.index.name = "date"
    calendar["partition"] = partition
    for name in partitions:
        calendar[f"is_{name}"] = (partition == name).to_numpy()
    calendar["iso_year"] = iso.year.to_numpy(dtype=np.int16)
    calendar["iso_week"] = iso.week.to_numpy(dtype=np.int8)
    calendar["week_id"] = week_id.to_numpy()
    calendar["partition_week_id"] = partition.astype(str) + ":" + week_id
    calendar["week_trading_day_count"] = (
        calendar.groupby("partition_week_id")["partition_week_id"].transform("size").astype(np.int8)
    )
    calendar["calendar_gap_days"] = index.to_series().diff().dt.days.fillna(0).astype(np.int16).to_numpy()

    split_weeks = sorted(
        calendar.groupby("week_id")["partition"].nunique().loc[lambda values: values > 1].index.tolist()
    )
    calendar["week_split_by_partition_boundary"] = calendar["week_id"].isin(split_weeks)
    sequence = pd.Series(index=index, dtype=np.int32)
    for name, group in calendar.groupby("partition", sort=False):
        ordered = pd.unique(group["partition_week_id"])
        mapping = {value: position for position, value in enumerate(ordered)}
        sequence.loc[group.index] = group["partition_week_id"].map(mapping).astype(np.int32)
    calendar["partition_week_sequence"] = sequence.astype(np.int32)

    partition_stats: dict[str, Any] = {}
    for name in partitions:
        group = calendar.loc[calendar["partition"] == name]
        counts = group.groupby("partition_week_id", sort=False).size()
        partition_stats[name] = {
            "daily_rows": int(len(group)),
            "first_trading_date": str(group.index.min().date()),
            "last_trading_date": str(group.index.max().date()),
            "weekly_decision_groups": int(len(counts)),
            "min_trading_days_per_group": int(counts.min()),
            "max_trading_days_per_group": int(counts.max()),
            "groups_with_fewer_than_5_trading_days": int((counts < 5).sum()),
            "one_day_groups": int((counts == 1).sum()),
            "first_group": str(counts.index[0]),
            "first_group_days": int(counts.iloc[0]),
            "last_group": str(counts.index[-1]),
            "last_group_days": int(counts.iloc[-1]),
        }
    long_gaps = [
        {
            "previous_date": str(index[position - 1].date()),
            "next_date": str(index[position].date()),
            "calendar_days": int((index[position] - index[position - 1]).days),
        }
        for position in range(1, len(index))
        if (index[position] - index[position - 1]).days > 4
    ]
    metadata = {
        "partition_statistics": partition_stats,
        "week_ids_split_by_partition_boundaries": split_weeks,
        "calendar_gaps_greater_than_4_days": long_gaps,
        "max_calendar_gap_days": int(calendar["calendar_gap_days"].max()),
    }
    return calendar, metadata


@dataclass(frozen=True)
class BuiltData:
    vw_simple: pd.DataFrame
    vw_log: pd.DataFrame
    vw_wealth: pd.DataFrame
    ew_simple: pd.DataFrame
    ew_log: pd.DataFrame
    ew_wealth: pd.DataFrame
    factors: pd.DataFrame
    calendar: pd.DataFrame
    metadata: dict[str, Any]


def construct_from_frozen_raw(config: dict[str, Any], raw_root: str | Path) -> BuiltData:
    raw_root = Path(raw_root)
    expected_columns = list(config["industry_columns"]["expected_source_order"])
    normalized_columns = list(config["industry_columns"]["normalized_order"])
    if expected_columns != normalized_columns:
        raise ValueError("v1 requires verified identity normalization for the 12 source industry names")

    industry_source = config["sources"]["industries_daily"]
    factor_source = config["sources"]["factors_daily"]
    industry_path = raw_root / industry_source["archive_filename"]
    factor_path = raw_root / factor_source["archive_filename"]
    if sha256_file(industry_path) != industry_source["archive_sha256"]:
        raise ValueError("industry raw archive checksum mismatch")
    if sha256_file(factor_path) != factor_source["archive_sha256"]:
        raise ValueError("factor raw archive checksum mismatch")

    industries_pct, industry_metadata = parse_industry_archive(
        industry_path, industry_source, expected_columns
    )
    factors_pct, factor_metadata = parse_factor_archive(factor_path, factor_source)
    for frame in industries_pct.values():
        frame.columns = normalized_columns

    start = pd.Timestamp(config["retained_sample"]["start"])
    end = pd.Timestamp(config["retained_sample"]["end"])
    bounded = {
        "vw": industries_pct["vw"].loc[start:end],
        "ew": industries_pct["ew"].loc[start:end],
        "factors": factors_pct.loc[start:end],
    }
    valid_indices = {
        name: frame.index[~frame.isna().any(axis=1)] for name, frame in bounded.items()
    }
    canonical_index = valid_indices["vw"].intersection(valid_indices["ew"], sort=False)
    canonical_index = canonical_index.intersection(valid_indices["factors"], sort=False).sort_values()
    if canonical_index.empty:
        raise ValueError("canonical date intersection is empty")

    alignment = {
        "calendar_rule": "strict intersection after rejecting rows containing official missing-value codes",
        "bounded_rows_before_alignment": {name: int(len(frame)) for name, frame in bounded.items()},
        "valid_rows_before_alignment": {name: int(len(index)) for name, index in valid_indices.items()},
        "rows_rejected_due_missing_codes": {
            name: int(frame.isna().any(axis=1).sum()) for name, frame in bounded.items()
        },
        "valid_dates_not_on_canonical_calendar": {
            name: int(len(index.difference(canonical_index))) for name, index in valid_indices.items()
        },
        "pairwise_source_date_differences_full_history": {
            "vw_not_ew": int(len(industries_pct["vw"].index.difference(industries_pct["ew"].index))),
            "ew_not_vw": int(len(industries_pct["ew"].index.difference(industries_pct["vw"].index))),
            "vw_not_factors": int(len(industries_pct["vw"].index.difference(factors_pct.index))),
            "factors_not_vw": int(len(factors_pct.index.difference(industries_pct["vw"].index))),
        },
        "canonical_rows": int(len(canonical_index)),
        "forward_fill_used": False,
        "imputation_used": False,
    }

    divisor = float(config["units"]["percent_to_decimal_divisor"])
    vw_simple = percent_to_decimal(bounded["vw"].loc[canonical_index], divisor)
    ew_simple = percent_to_decimal(bounded["ew"].loc[canonical_index], divisor)
    factors_decimal = percent_to_decimal(bounded["factors"].loc[canonical_index], divisor)
    factors = pd.DataFrame(
        {
            "market_excess_return": factors_decimal["Mkt-RF"],
            "smb": factors_decimal["SMB"],
            "hml": factors_decimal["HML"],
            "risk_free_return": factors_decimal["RF"],
        },
        index=canonical_index,
    )
    factors["market_total_return"] = factors["market_excess_return"] + factors["risk_free_return"]
    factors.index.name = "date"

    for name, frame in (("vw", vw_simple), ("ew", ew_simple)):
        if frame.isna().any().any():
            raise ValueError(f"missing canonical {name} industry observation")
        if not np.all(frame.to_numpy() > -1.0):
            raise ValueError(f"{name} contains a simple return outside the log-return domain")
    if factors.isna().any().any():
        raise ValueError("missing canonical factor observation")

    vw_log = np.log1p(vw_simple)
    ew_log = np.log1p(ew_simple)
    vw_log.index.name = ew_log.index.name = "date"
    vw_wealth = normalized_wealth_index(vw_simple)
    ew_wealth = normalized_wealth_index(ew_simple)
    calendar, calendar_metadata = build_calendar(canonical_index, config["partitions"])

    metadata = {
        "source_parsing": {
            "industries": industry_metadata,
            "factors": factor_metadata,
        },
        "source_coverage": {
            "industries_vw": {
                "first_date": str(industries_pct["vw"].index.min().date()),
                "last_date": str(industries_pct["vw"].index.max().date()),
                "rows": int(len(industries_pct["vw"])),
            },
            "industries_ew": {
                "first_date": str(industries_pct["ew"].index.min().date()),
                "last_date": str(industries_pct["ew"].index.max().date()),
                "rows": int(len(industries_pct["ew"])),
            },
            "factors": {
                "first_date": str(factors_pct.index.min().date()),
                "last_date": str(factors_pct.index.max().date()),
                "rows": int(len(factors_pct)),
            },
        },
        "retained_coverage": {
            "first_date": str(canonical_index.min().date()),
            "last_date": str(canonical_index.max().date()),
            "rows": int(len(canonical_index)),
            "requested_start": str(start.date()),
            "requested_end": str(end.date()),
        },
        "alignment": alignment,
        "calendar": calendar_metadata,
        "units": {
            "source": "percent simple returns",
            "canonical_simple": "decimal simple returns",
            "canonical_log": "natural log1p of decimal simple returns",
            "conversion": "divide source values by 100 exactly once",
            "market_total_return": "decimal Mkt-RF plus decimal RF",
        },
        "columns": {
            "industry_original": expected_columns,
            "industry_normalized": normalized_columns,
            "industry_mapping": dict(zip(expected_columns, normalized_columns)),
            "factor_original": list(factor_source["required_source_columns"]),
            "factor_normalized": list(factors.columns),
        },
    }
    return BuiltData(vw_simple, vw_log, vw_wealth, ew_simple, ew_log, ew_wealth, factors, calendar, metadata)


def verify_data_manifest(
    manifest_path: str | Path | None = None, config_path: str | Path = DEFAULT_CONFIG
) -> dict[str, Any]:
    config_path = Path(config_path)
    config = load_config(config_path)
    if manifest_path is None:
        manifest_path = ROOT / config["paths"]["manifest"]
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "four_cell_v2_data_manifest/v1":
        raise ValueError("unexpected four_cell_v2 data manifest schema")
    mismatches = []
    for relative_path, record in manifest["files"].items():
        path = ROOT / relative_path
        if not path.is_file():
            mismatches.append(f"missing {relative_path}")
            continue
        if sha256_file(path) != record["sha256"] or path.stat().st_size != record["size_bytes"]:
            mismatches.append(f"hash/size mismatch {relative_path}")
    if mismatches:
        raise ValueError("four_cell_v2 data manifest verification failed: " + "; ".join(mismatches))
    return manifest


def load_panel(
    weighting: str = "vw",
    return_kind: str = "simple",
    partition: str | None = None,
    artifact_root: str | Path | None = None,
    verify: bool = True,
    config_path: str | Path = DEFAULT_CONFIG,
) -> pd.DataFrame:
    config = load_config(config_path)
    if weighting not in ("vw", "ew") or return_kind not in ("simple", "log"):
        raise ValueError("weighting must be vw/ew and return_kind must be simple/log")
    if verify and artifact_root is None:
        verify_data_manifest(config_path=config_path)
    root = Path(artifact_root) if artifact_root is not None else ROOT / config["paths"]["artifact_root"]
    filename = config["outputs"][f"{weighting}_{return_kind}_returns"]
    frame = pd.read_parquet(root / filename)
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    if partition is not None:
        calendar = load_calendar(artifact_root=root, verify=False, config_path=config_path)
        if partition not in config["partitions"]:
            raise ValueError(f"unknown partition {partition!r}")
        frame = frame.loc[calendar.index[calendar["partition"] == partition]]
    return frame


def load_factors(
    partition: str | None = None,
    artifact_root: str | Path | None = None,
    verify: bool = True,
    config_path: str | Path = DEFAULT_CONFIG,
) -> pd.DataFrame:
    config = load_config(config_path)
    if verify and artifact_root is None:
        verify_data_manifest(config_path=config_path)
    root = Path(artifact_root) if artifact_root is not None else ROOT / config["paths"]["artifact_root"]
    frame = pd.read_parquet(root / config["outputs"]["factors"])
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    if partition is not None:
        calendar = load_calendar(artifact_root=root, verify=False, config_path=config_path)
        if partition not in config["partitions"]:
            raise ValueError(f"unknown partition {partition!r}")
        frame = frame.loc[calendar.index[calendar["partition"] == partition]]
    return frame


def load_calendar(
    artifact_root: str | Path | None = None,
    verify: bool = True,
    config_path: str | Path = DEFAULT_CONFIG,
) -> pd.DataFrame:
    config = load_config(config_path)
    if verify and artifact_root is None:
        verify_data_manifest(config_path=config_path)
    root = Path(artifact_root) if artifact_root is not None else ROOT / config["paths"]["artifact_root"]
    frame = pd.read_parquet(root / config["outputs"]["calendar"])
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    return frame


def load_bundle(
    weighting: str = "vw",
    partition: str | None = None,
    verify: bool = True,
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, pd.DataFrame]:
    if verify:
        verify_data_manifest(config_path=config_path)
    return {
        "simple_returns": load_panel(weighting, "simple", partition, verify=False, config_path=config_path),
        "log_returns": load_panel(weighting, "log", partition, verify=False, config_path=config_path),
        "factors": load_factors(partition, verify=False, config_path=config_path),
        "calendar": load_calendar(verify=False, config_path=config_path).loc[
            lambda frame: frame["partition"].eq(partition) if partition is not None else np.ones(len(frame), bool)
        ],
    }
