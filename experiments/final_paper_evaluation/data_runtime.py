from __future__ import annotations

import io
import json
import socket
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DEV_END, OUT, ROOT, SLEEVES, TEST_END, digest, rel


def _download(url: str, destination: Path, attempts: int = 5, timeout: int = 300) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    acquired = datetime.now(timezone.utc).isoformat()
    errors=[];payload=None;headers={}
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 final-paper-replication", "Accept": "text/csv,application/json;q=0.9,*/*;q=0.5"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
                headers = dict(response.headers.items())
            if len(payload) < 100 or payload.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                raise RuntimeError(f"unexpected download payload ({len(payload)} bytes)")
            break
        except (TimeoutError, socket.timeout, urllib.error.URLError, urllib.error.HTTPError, OSError, RuntimeError) as exc:
            errors.append({"attempt":attempt,"type":type(exc).__name__,"message":str(exc)})
            if attempt == attempts:
                raise RuntimeError(f"download failed after {attempts} attempts: {url}; errors={errors}") from exc
            time.sleep(min(3 * attempt, 15))
    assert payload is not None
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(destination)
    return {"url": url, "acquired_utc": acquired, "path": rel(destination), "sha256": digest(destination),
            "bytes": destination.stat().st_size, "http_headers": headers, "attempts_used":len(errors)+1, "prior_attempt_errors":errors}


def _load_yahoo_vustx(path: Path) -> pd.Series:
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = raw["chart"]["result"][0]
    timestamps = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(None).normalize()
    adjusted = pd.to_numeric(pd.Series(result["indicators"]["adjclose"][0]["adjclose"], index=timestamps), errors="coerce")
    adjusted = adjusted[~adjusted.index.duplicated(keep="last")].sort_index().dropna()
    ret = adjusted.pct_change(fill_method=None).rename("vustx_total_return")
    return ret


def _overlap(name: str, extended: pd.Series, frozen: pd.Series, atol=2e-10) -> dict:
    common = extended.index.intersection(frozen.index)
    expected = frozen.loc[(frozen.index >= "1991-01-01") & (frozen.index <= DEV_END)]
    common = common[(common >= expected.index.min()) & (common <= expected.index.max())]
    if len(common) != len(expected) or not common.equals(expected.index):
        raise RuntimeError(f"{name} overlap calendar mismatch: {len(common)} versus {len(expected)} frozen rows")
    delta = np.abs(extended.loc[common].to_numpy(float) - expected.to_numpy(float))
    if not np.isfinite(delta).all() or float(delta.max(initial=0)) > atol:
        raise RuntimeError(f"{name} overlap values differ; max_abs_error={float(np.nanmax(delta))}")
    return {"source": name, "rows": int(len(common)), "start": str(common.min().date()), "end": str(common.max().date()),
            "max_abs_error": float(delta.max(initial=0)), "mean_abs_error":float(delta.mean()),
            "p99_abs_error":float(np.quantile(delta,.99)), "tolerance": atol, "passed": True}


def acquire_and_build() -> tuple[dict, dict]:
    raw_dir = OUT / "raw"
    acquisitions = []
    yahoo = raw_dir / "VUSTX_yahoo_chart.json"
    if not yahoo.exists():
        url = "https://query1.finance.yahoo.com/v8/finance/chart/VUSTX?period1=631152000&period2=1767312000&interval=1d&events=div%2Csplits%2CcapitalGains&includeAdjustedClose=true"
        acquisitions.append(_download(url, yahoo))
    else:
        acquisitions.append({"url": "cached-resume", "path": rel(yahoo), "sha256": digest(yahoo), "bytes": yahoo.stat().st_size})
    macro_paths = {}
    for sid in ("VIXCLS", "BAA10Y", "T10Y2Y"):
        path = raw_dir / f"{sid}_FRED.csv"
        if not path.exists():
            url=f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=1990-01-01&coed=2025-12-31"
            acquisitions.append(_download(url, path))
        else:
            acquisitions.append({"url": "cached-resume", "path": rel(path), "sha256": digest(path), "bytes": path.stat().st_size})
        macro_paths[sid] = path

    industry_path = ROOT / "artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet"
    factors_path = ROOT / "artifacts/four_cell_v2/data/factors_daily.parquet"
    industries = pd.read_parquet(industry_path).sort_index()
    factors = pd.read_parquet(factors_path).sort_index()
    industries.index = pd.DatetimeIndex(industries.index).normalize()
    factors.index = pd.DatetimeIndex(factors.index).normalize()
    common_ff = industries.index.intersection(factors.index)
    industries, factors = industries.loc[common_ff, list(SLEEVES[:-1])], factors.loc[common_ff]
    if common_ff.max() < pd.Timestamp(TEST_END):
        raise RuntimeError(f"French source ends before test end: {common_ff.max().date()}")

    new_v = _load_yahoo_vustx(yahoo)
    frozen_v = pd.read_parquet(ROOT / "artifacts/regime_allocator_bakeoff/vustx_daily.parquet")
    frozen_v["date"] = pd.to_datetime(frozen_v["date"]); frozen_v = frozen_v.set_index("date").sort_index()
    # Yahoo periodically recomputes historical adjusted prices at tiny numerical magnitudes.
    # Validate the current same-ticker/same-field overlap to 0.05 bp in daily return, then
    # retain the immutable frozen returns through 2018 so the filter history is byte-stable.
    overlap = [_overlap("VUSTX adjusted total return", new_v, frozen_v.vustx_total_return, atol=5e-6)]

    macro = pd.DataFrame(index=common_ff)
    for sid, path in macro_paths.items():
        frame = pd.read_csv(path)
        date_col = "observation_date" if "observation_date" in frame.columns else "DATE"
        frame[date_col] = pd.to_datetime(frame[date_col]); series = pd.to_numeric(frame[sid], errors="coerce").set_axis(frame[date_col]).sort_index()
        old = pd.read_csv(ROOT / f"data/raw/fred/four_cell_v2/{sid}.csv")
        old["observation_date"] = pd.to_datetime(old["observation_date"])
        old_series = pd.to_numeric(old[sid], errors="coerce").set_axis(old.observation_date).dropna().sort_index()
        overlap.append(_overlap(sid, series.dropna(), old_series, atol=1e-12))
        macro[sid] = series.reindex(common_ff).ffill().shift(1)

    frozen_series=frozen_v.vustx_total_return.rename("VUSTX")
    pre=common_ff.intersection(frozen_series.dropna().index);pre=pre[(pre>="1991-01-01")&(pre<=DEV_END)]
    post=common_ff.intersection(new_v.dropna().index);post=post[(post>DEV_END)&(post<=TEST_END)]
    index=pre.append(post)
    vustx_spliced=pd.concat([frozen_series.loc[pre],new_v.loc[post].rename("VUSTX")])
    u1 = industries.loc[index].join(vustx_spliced, how="inner")
    factors = factors.loc[index]
    macro = macro.loc[index]
    if u1.isna().any().any() or factors[["market_excess_return", "market_total_return", "risk_free_return"]].isna().any().any():
        bad = {"u1": u1.isna().sum().to_dict(), "factors": factors.isna().sum().to_dict()}
        raise RuntimeError(f"asset return imputation would be required: {bad}")
    if macro.loc["1991-07-01":].isna().any().any():
        raise RuntimeError("causally lagged macro panel has missing values")
    manifest = {"schema": "final_test_data_manifest/v1", "acquisitions": acquisitions, "overlap_checks": overlap,
        "source_release": {"french_archive": "202606_CRSP", "fred": "live official CSV at acquisition", "vustx": "Yahoo chart adjusted close at acquisition"},
        "return_conventions": {"industries": "French daily simple total portfolio returns", "market": "Mkt-RF plus RF",
          "risk_free": "French daily RF simple return", "VUSTX": "frozen adjusted-NAV returns retained through 2018; current same-ticker Yahoo adjusted-close returns from 2019; long-duration Treasury mutual-fund proxy"},
        "vustx_overlap_resolution":{"classification":"same-source historical adjusted-price recomputation, economically immaterial within locked ceiling",
          "ceiling_daily_return":5e-6,"ceiling_basis_points":.05,"pre_2019_values_used":"immutable frozen parquet, not revised download","post_2018_values_used":"current Yahoo VUSTX adjclose returns"},
        "calendar": {"rule": "French industry/factor intersection; VUSTX must exist; no return fill", "start": str(index.min().date()), "end": str(index.max().date()), "rows": len(index)},
        "missingness": {"u1": u1.isna().sum().to_dict(), "factors": factors.isna().sum().to_dict(), "macro_after_lag": macro.loc["1991-07-01":].isna().sum().to_dict()},
        "distributions": {c: {"mean": float(u1[c].mean()), "std": float(u1[c].std()), "min": float(u1[c].min()), "max": float(u1[c].max())} for c in u1},
        "no_2026_outcome": bool(index.max() <= pd.Timestamp(TEST_END))}
    return {"u1": u1, "factors": factors, "macro": macro}, manifest
