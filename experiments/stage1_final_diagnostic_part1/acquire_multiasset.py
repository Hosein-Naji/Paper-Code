"""Acquire pre-2019 adjusted-NAV histories for the Part-1 data-quality gate.

This script never requests or materializes an observation dated after 2018-12-31.
Yahoo's chart ``adjclose`` field is used only as an acquisition source; issuer
inception/category evidence is recorded separately in the final data audit.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "stage1_final_diagnostic_part1"
RAW = ART / "raw"
END_EXCLUSIVE = 1546300800  # 2019-01-01 00:00:00 UTC
START = 631152000  # 1990-01-01, permits a one-year coverage audit
HARD_MAX = pd.Timestamp("2018-12-31")
TICKERS = ["VFINX", "NAESX", "FEMKX", "VBMFX", "VUSTX", "VWEHX", "VWESX", "FSAGX"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(ticker: str) -> tuple[pd.Series | None, dict]:
    query = urllib.parse.urlencode({
        "period1": START, "period2": END_EXCLUSIVE, "interval": "1d",
        "events": "history", "includeAdjustedClose": "true",
    })
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 stage1-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            payload = response.read()
        raw_path = RAW / f"{ticker}_pre2019.json"
        raw_path.write_bytes(payload)
        obj = json.loads(payload)
        result = obj["chart"]["result"][0]
        dates = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(None).normalize()
        adj = result["indicators"]["adjclose"][0]["adjclose"]
        s = pd.Series(adj, index=dates, name=ticker, dtype=float).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        s = s.loc[s.index <= HARD_MAX]
        if len(s) and s.index.max() > HARD_MAX:
            raise AssertionError("hard date guard failed")
        return s, {"ticker": ticker, "status": "downloaded", "url": url,
                   "raw_file": str(raw_path.relative_to(ROOT)), "raw_sha256": sha256(raw_path)}
    except Exception as exc:
        return None, {"ticker": ticker, "status": "failed", "url": url,
                      "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    series, attempts = {}, []
    for ticker in TICKERS:
        s, row = fetch(ticker)
        attempts.append(row)
        if s is not None:
            series[ticker] = s
        time.sleep(0.15)
    frame = pd.concat(series.values(), axis=1).sort_index() if series else pd.DataFrame()
    if len(frame) and frame.index.max() > HARD_MAX:
        raise AssertionError("post-2018 adjusted NAV materialized")
    prices_path = ART / "multiasset_adjusted_nav_pre2019.parquet"
    returns_path = ART / "multiasset_daily.parquet"
    if len(frame):
        frame.rename_axis("date").to_parquet(prices_path)
        ret = frame.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        ret.rename_axis("date").to_parquet(returns_path)
    manifest = {
        "schema": "stage1_part1_acquisition/v1",
        "requested_start": "1990-01-01",
        "requested_end_exclusive": "2019-01-01",
        "hard_maximum": "2018-12-31",
        "field": "chart.indicators.adjclose",
        "attempts": attempts,
        "outputs": {},
    }
    for p in (prices_path, returns_path):
        if p.exists():
            manifest["outputs"][str(p.relative_to(ROOT))] = sha256(p)
    (ART / "acquisition_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"downloaded": sorted(series), "rows": len(frame),
                      "max_date": str(frame.index.max().date()) if len(frame) else None}, indent=2))


if __name__ == "__main__":
    main()
