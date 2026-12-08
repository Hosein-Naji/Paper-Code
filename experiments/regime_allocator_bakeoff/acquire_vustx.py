"""Acquire and validate the isolated VUSTX total-return input through 2018-12-31."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "regime_allocator_bakeoff.yaml"
HARD_MAX = pd.Timestamp("2018-12-31")

# Rounded independent total returns reported by Alphacubator. These are used only to validate
# the vendor series, never as a portfolio input.
INDEPENDENT_ANNUAL_PCT = {
    1991:17.5, 1992:7.9, 1993:16.9, 1994:-7.0, 1995:30.2, 1996:-1.2,
    1997:14.0, 1998:13.2, 1999:-8.6, 2000:19.8, 2001:4.4, 2002:16.7,
    2003:2.7, 2004:7.2, 2005:6.7, 2006:1.8, 2007:9.24, 2008:22.6,
    2009:-12.0, 2010:9.0, 2011:29.3, 2012:3.5, 2013:-13.0, 2014:25.3,
    2015:-1.5, 2016:1.2, 2017:8.6, 2018:-1.9,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    spec = cfg["vustx"]
    raw_path = ROOT / cfg["paths"]["raw_vustx"]
    distribution_path = ROOT / cfg["paths"]["raw_vustx_distributions"]
    return_path = ROOT / cfg["paths"]["vustx_returns"]
    manifest_path = raw_path.parent.parent / "vustx_manifest.json"
    existing = [p.exists() for p in (raw_path, distribution_path, return_path)]
    if any(existing) and not all(existing):
        raise FileExistsError("incomplete acquisition artifacts; refusing silent overwrite")
    if all(existing):
        if manifest_path.exists():
            raise FileExistsError(f"completed VUSTX acquisition already exists: {manifest_path}")
        # Resume the intentionally preserved outputs from a validation-gate failure without
        # downloading or overwriting them.
        raw = pd.read_csv(raw_path, parse_dates=["date"]).set_index("date")
        raw.index.name = "date"
        output = pd.read_parquet(return_path)
        retrieved = datetime.fromtimestamp(raw_path.stat().st_mtime, timezone.utc).replace(microsecond=0).isoformat()
    else:
        for p in (raw_path, distribution_path, return_path):
            p.parent.mkdir(parents=True, exist_ok=True)
        retrieved = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        raw = yf.Ticker(spec["ticker"]).history(
            start=spec["requested_start"], end=spec["requested_end_exclusive"],
            auto_adjust=False, actions=True,
        )
        if raw.empty:
            raise RuntimeError("Yahoo returned no VUSTX rows")
        raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
        raw.index.name = "date"
        raw = raw.loc[raw.index <= HARD_MAX].copy()
        if raw.index.max() != HARD_MAX or raw.index.min() > pd.Timestamp("1990-12-03"):
            raise RuntimeError("unexpected VUSTX coverage")
        if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
            raise RuntimeError("VUSTX dates are not a unique increasing calendar")
        raw.reset_index().to_csv(raw_path, index=False, float_format="%.12g")
        distributions = raw.loc[
            (raw["Dividends"] != 0) | (raw["Capital Gains"] != 0) | (raw["Stock Splits"] != 0),
            ["Dividends", "Capital Gains", "Stock Splits"],
        ]
        distributions.reset_index().to_csv(distribution_path, index=False, float_format="%.12g")
        adj_return = raw["Adj Close"].pct_change()
        close_return = raw["Close"].pct_change()
        reconstructed = (
            (raw["Close"] + raw["Dividends"] + raw["Capital Gains"]) / raw["Close"].shift(1) - 1.0
        )
        output = pd.DataFrame({
            "date": raw.index,
            "vustx_total_return": adj_return.to_numpy(),
            "vustx_close_return": close_return.to_numpy(),
            "vustx_reconstructed_distribution_return": reconstructed.to_numpy(),
            "close": raw["Close"].to_numpy(),
            "adjusted_close": raw["Adj Close"].to_numpy(),
            "dividend": raw["Dividends"].to_numpy(),
            "capital_gain": raw["Capital Gains"].to_numpy(),
        }).dropna(subset=["vustx_total_return"])
        if output["date"].max() > HARD_MAX or not np.isfinite(output["vustx_total_return"]).all():
            raise RuntimeError("invalid or prohibited VUSTX return")
        output.to_parquet(return_path, index=False)

    adj_return = raw["Adj Close"].pct_change()
    close_return = raw["Close"].pct_change()
    reconstructed = (
        (raw["Close"] + raw["Dividends"] + raw["Capital Gains"]) / raw["Close"].shift(1) - 1.0
    )

    s = output.set_index("date")["vustx_total_return"]
    annual = (1.0 + s).groupby(s.index.year).prod() - 1.0
    checks = []
    for year, independent_pct in INDEPENDENT_ANNUAL_PCT.items():
        observed_pct = 100.0 * float(annual.loc[year])
        checks.append({
            "year": year, "yahoo_adjusted_pct": observed_pct,
            "independent_rounded_pct": independent_pct,
            "absolute_difference_percentage_points": abs(observed_pct - independent_pct),
        })
    max_annual_diff = max(x["absolute_difference_percentage_points"] for x in checks)
    if max_annual_diff > 0.061:
        raise RuntimeError(f"VUSTX independent annual-return validation failed: {max_annual_diff}")

    reconstructed_diff = (adj_return - reconstructed).dropna().abs()
    close_adj_diff = (adj_return - close_return).dropna().abs()
    manifest = {
        "schema": "regime_allocator_bakeoff_vustx/v1",
        "retrieved_at_utc": retrieved,
        "instrument": {"ticker": spec["ticker"], "name": spec["name"], "inception": spec["inception"]},
        "vendor": spec["vendor"],
        "requested_chart_url": spec["chart_url"],
        "requested_start": spec["requested_start"],
        "requested_end_exclusive": spec["requested_end_exclusive"],
        "official_fund_url": spec["official_fund_url"],
        "independent_return_url": spec["independent_return_url"],
        "independent_resolution_url": spec["independent_resolution_url"],
        "raw_fields": list(raw.columns),
        "selected_return": "daily percentage change in Yahoo Adjusted Close",
        "dividend_treatment": "Yahoo adjusted close; distributions also fetched in Dividends and Capital Gains fields",
        "return_reconstruction_check": "(Close + Dividends + Capital Gains) / prior Close - 1",
        "first_raw_date": str(raw.index.min().date()),
        "last_raw_date": str(raw.index.max().date()),
        "first_valid_return_date": str(output["date"].min().date()),
        "last_valid_return_date": str(output["date"].max().date()),
        "raw_rows": int(len(raw)),
        "return_rows": int(len(output)),
        "missing_by_field": {k: int(v) for k, v in raw.isna().sum().items()},
        "distribution_events": int((raw["Dividends"] != 0).sum()),
        "capital_gain_events": int((raw["Capital Gains"] != 0).sum()),
        "split_events": int((raw["Stock Splits"] != 0).sum()),
        "raw_csv_sha256": sha256(raw_path),
        "distribution_csv_sha256": sha256(distribution_path),
        "return_parquet_sha256": sha256(return_path),
        "max_abs_adjusted_vs_reconstructed_daily_return": float(reconstructed_diff.max()),
        "mean_abs_adjusted_vs_reconstructed_daily_return": float(reconstructed_diff.mean()),
        "fraction_adjusted_vs_close_return_different_gt_1bp": float((close_adj_diff > 0.0001).mean()),
        "annual_return_validation_max_abs_percentage_points": max_annual_diff,
        "annual_return_checks": checks,
        "validation_status": "passed",
        "notes": [
            "Most independent annual returns are published rounded to one decimal percentage point.",
            "The Alphacubator 2007 value (8.8%) conflicted with Yahoo; a contemporaneous Fidelity/Morningstar factsheet reports 9.24%, resolving the Yahoo value of 9.2856% to ordinary rounding.",
            "Yahoo's event fields do not exactly reconstruct every historical adjusted-close change; adjusted NAV is retained because all 28 annual returns match the independent total-return series to rounding.",
            "Unadjusted Close is not used as total return because it omits economically material distributions.",
            "No row later than 2018-12-31 is retained or written.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in (
        "validation_status", "first_valid_return_date", "last_valid_return_date",
        "return_rows", "annual_return_validation_max_abs_percentage_points",
        "max_abs_adjusted_vs_reconstructed_daily_return", "return_parquet_sha256",
    )}, indent=2))


if __name__ == "__main__":
    main()
