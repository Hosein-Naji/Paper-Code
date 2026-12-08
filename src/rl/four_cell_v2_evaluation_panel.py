"""Post-training evaluation-panel builder for Generation 3.

This module is deliberately separate from the frozen training panel. Importing it performs no
I/O. ``build_evaluation_panel`` is the only entry point that can materialize 2019-2025 rows and
requires the caller to pass the exact unseal acknowledgement.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd

from ..four_cell_v2_data import load_config as load_data_config
from ..four_cell_v2_diagnostic import (
    INDUSTRIES, MACRO_COLUMNS, EMISSION_COLUMNS, load_diagnostic_config,
    predictive_term_structure,
)
from ..regime_engines import TVTPGaussianHMM
from .four_cell_v2_panel import (
    TRAIN_END, VALIDATION_END, MARKET_FEATURES, TREATMENT_COLUMNS,
    CONVENTIONAL_H1_COLUMNS, STAGE1_HORIZON, panel_signature,
)

ROOT = Path(__file__).resolve().parents[2]
EVALUATION_START = pd.Timestamp("2019-01-01")
EVALUATION_END = pd.Timestamp("2025-12-31")
UNSEAL_ACKNOWLEDGEMENT = "OPEN-GENERATION3-EVALUATION-2019-2025"


class FrozenTransform:
    def __init__(self, lower, upper, mean, scale):
        self.lower, self.upper, self.mean, self.scale = lower, upper, mean, scale

    def apply(self, frame):
        return (frame.clip(self.lower, self.upper, axis="columns") - self.mean) / self.scale


def _fit_training_transform(frame, q=(0.01, 0.99)):
    if frame.empty or frame.index.max() > TRAIN_END:
        raise ValueError("transform fit must contain training rows only")
    lower, upper = frame.quantile(q[0]), frame.quantile(q[1])
    clipped = frame.clip(lower, upper, axis="columns")
    return FrozenTransform(lower, upper, clipped.mean(), clipped.std(ddof=0).replace(0.0, 1.0))


def _dependence_features(industries, window=63):
    arr = industries.to_numpy(float)
    avg_corr = np.full(len(arr), np.nan)
    pc1 = np.full(len(arr), np.nan)
    for i in range(window - 1, len(arr)):
        x = arr[i - window + 1:i + 1]
        covariance = np.cov(x, rowvar=False, ddof=1)
        sd = np.sqrt(np.clip(np.diag(covariance), 1e-18, None))
        correlation = covariance / np.outer(sd, sd)
        avg_corr[i] = correlation[np.triu_indices_from(correlation, 1)].mean()
        eigenvalues = np.linalg.eigvalsh(covariance)
        pc1[i] = eigenvalues[-1] / max(eigenvalues.sum(), 1e-18)
    return pd.DataFrame({"avg_corr_63": avg_corr, "pc1_share_63": pc1}, index=industries.index)


def _common_market_features(vw, market):
    r2 = vw.pow(2)
    dependence = _dependence_features(vw)
    wealth = (1.0 + market).cumprod()
    out = pd.DataFrame(index=vw.index)
    for column in INDUSTRIES:
        out[f"{column}_vol21"] = np.sqrt(r2[column].rolling(21).mean() * 252.0)
    out["market_vol21"] = np.sqrt(market.pow(2).rolling(21).mean() * 252.0)
    out["market_vol63"] = np.sqrt(market.pow(2).rolling(63).mean() * 252.0)
    out = out.join(dependence)
    out["market_drawdown"] = wealth / wealth.cummax() - 1.0
    if list(out.columns) != MARKET_FEATURES:
        raise AssertionError("evaluation market-feature order drift")
    return out


def _stage1_features(underlying, industries):
    r2 = underlying.pow(2)
    negative2 = underlying.where(underlying < 0, 0.0).pow(2)
    dependence = _dependence_features(industries)
    iso = underlying.index.isocalendar()
    group = pd.Series(list(zip(iso.year, iso.week)), index=underlying.index)
    rows = []
    for _, locations in group.groupby(group, sort=False).groups.items():
        index = pd.DatetimeIndex(locations)
        returns = underlying.loc[index]
        rows.append((index[-1], float((returns ** 2).sum()),
                     float((returns.where(returns < 0, 0.0) ** 2).sum()), len(returns)))
    weekly = pd.DataFrame(rows, columns=["date", "rv", "down", "n"]).set_index("date")
    medium_rv, medium_n = weekly["rv"].rolling(4).sum(), weekly["n"].rolling(4).sum()
    features = pd.DataFrame(index=weekly.index)
    features["log_rv_short"] = np.log(weekly["rv"].clip(lower=1e-12))
    features["log_rv_medium"] = np.log(medium_rv.clip(lower=1e-12))
    features["rv_ratio"] = (weekly["rv"] / weekly["n"]) / (medium_rv / medium_n).clip(lower=1e-12)
    features["downside_share"] = weekly["down"].rolling(4).sum() / medium_rv.clip(lower=1e-12)
    features = features.join(dependence.loc[weekly.index])
    target_variance = medium_rv / medium_n
    features = features[EMISSION_COLUMNS].replace([np.inf, -np.inf], np.nan)
    valid = features.notna().all(axis=1) & target_variance.notna()
    return features.loc[valid], target_variance.loc[valid]


def _causal_macro(market_dates, diagnostic_config):
    root = ROOT / diagnostic_config["paths"]["macro_raw"]
    aligned = {}
    for source_id, specification in diagnostic_config["macro"]["sources"].items():
        raw = pd.read_csv(root / specification["file"], parse_dates=["observation_date"])
        values = pd.to_numeric(raw.set_index("observation_date")[source_id], errors="coerce").sort_index()
        aligned[source_id] = values.reindex(market_dates).ffill().shift(1)
    out = pd.DataFrame(aligned, index=market_dates).rename(
        columns={"VIXCLS": "vix", "BAA10Y": "baa10y_lag1", "T10Y2Y": "t10y2y_lag1"})
    out["log_vix_lag1"] = np.log(out.pop("vix"))
    out = out[MACRO_COLUMNS]
    if out.iloc[1:].isna().any().any():
        raise ValueError("causal macro panel contains an unexpected gap")
    return out


def _fit_and_filter_stage1(market, vw, macro, cfg):
    features, realized_variance = _stage1_features(market, vw)
    macro_features = macro.reindex(features.index, method="ffill")
    keep = macro_features.notna().all(axis=1)
    features = features.loc[keep]
    realized_variance = realized_variance.loc[keep]
    macro_features = macro_features.loc[keep]
    training = features.index <= TRAIN_END
    x_transform = _fit_training_transform(features.loc[training])
    z_transform = _fit_training_transform(macro_features.loc[training])
    x = x_transform.apply(features).to_numpy()
    z = z_transform.apply(macro_features).to_numpy()
    best = None
    for seed in cfg["stage1"]["restarts"]:
        try:
            model = TVTPGaussianHMM(3, n_iter=cfg["stage1"]["max_em_iterations"],
                                    random_state=seed, beta_l2=cfg["stage1"]["beta_l2"])
            model.fit(x[training], z[training])
            if np.isfinite(model.loglik_) and (best is None or model.loglik_ > best[0]):
                best = (model.loglik_, model, seed)
        except Exception:
            continue
    if best is None:
        raise RuntimeError("all frozen Stage-1 restarts failed")
    model = best[1]
    filtered = model.filtered(x, z)
    state_variance = np.asarray([
        (filtered[training, state] * realized_variance.loc[training]).sum()
        / filtered[training, state].sum() for state in range(3)
    ])
    order = np.argsort(state_variance)
    terms = np.stack([
        predictive_term_structure(model, filtered[i], z[i], (1, STAGE1_HORIZON))[:, order]
        for i in range(len(features))
    ])
    columns = ([f"p_current_{s}" for s in ("low", "intermediate", "high")]
               + CONVENTIONAL_H1_COLUMNS
               + [f"p_h8_{s}" for s in ("low", "intermediate", "high")])
    probabilities = pd.DataFrame(terms.reshape(len(features), 9), index=features.index, columns=columns)
    metadata = {"best_seed": int(best[2]), "training_loglik": float(best[0]),
                "state_realized_variance_ordered": np.sort(state_variance).tolist()}
    return probabilities, metadata


def _weekly_calendar(dates):
    iso = dates.isocalendar()
    keys = list(zip(iso.year, iso.week))
    return pd.DatetimeIndex([dates[i] for i in range(1, len(dates)) if keys[i] != keys[i - 1]])


def _verify_development_probabilities(probabilities, stage1_metadata):
    root = ROOT / "artifacts" / "four_cell_v2" / "stage2"
    frozen_treatment = pd.read_parquet(root / "treatment_h8.parquet")
    frozen_h1 = pd.read_parquet(root / "conventional_h1.parquet")
    frozen_metadata = json.loads((root / "treatment_h8_meta.json").read_text(encoding="utf-8"))
    if (stage1_metadata["best_seed"] != frozen_metadata["best_seed"]
            or abs(stage1_metadata["training_loglik"] - frozen_metadata["training_loglik"]) > 0.01
            or not np.allclose(stage1_metadata["state_realized_variance_ordered"],
                               frozen_metadata["state_realized_variance_ordered"],
                               rtol=1e-3, atol=1e-10)):
        raise AssertionError("full-history Stage-1 fit does not reproduce frozen model provenance")
    common = frozen_treatment.index.intersection(probabilities.index)
    missing = frozen_treatment.index.difference(probabilities.index)
    # The development-only build ends on Monday 2018-12-31 and consequently labels that
    # cutoff-truncated ISO week at Monday. In the complete calendar the same week ends on Friday
    # 2019-01-04. It cannot be compared without using post-cutoff observations; every earlier,
    # completed weekly filter value must still reproduce exactly.
    if (len(missing) > 1 or (len(missing) == 1 and missing[0] != VALIDATION_END)
            or len(common) != len(frozen_treatment) - len(missing)):
        raise AssertionError("unexpected development/full-history weekly-index mismatch")
    if not common.equals(frozen_h1.index.intersection(probabilities.index)):
        raise AssertionError("frozen treatment and h1 comparison calendars differ")
    candidate_treatment = probabilities.loc[common, TREATMENT_COLUMNS]
    candidate_h1 = probabilities.loc[common, CONVENTIONAL_H1_COLUMNS]
    candidate_treatment_values = candidate_treatment.to_numpy()
    frozen_treatment_values = frozen_treatment.loc[common].to_numpy()
    # Re-fitting the frozen model through the same optimizer can differ at ~1e-6 across BLAS
    # thread layouts. Require a much tighter-than-economic tolerance and identical argmax states.
    treatment_delta = np.abs(candidate_treatment_values - frozen_treatment_values)
    current_mismatch = int(np.count_nonzero(
        candidate_treatment_values[:, :3].argmax(axis=1)
        != frozen_treatment_values[:, :3].argmax(axis=1)))
    h8_mismatch = int(np.count_nonzero(
        candidate_treatment_values[:, 3:].argmax(axis=1)
        != frozen_treatment_values[:, 3:].argmax(axis=1)))
    if (treatment_delta.max() > 5e-4 or treatment_delta.mean() > 1e-5
            or current_mismatch or h8_mismatch):
        raise AssertionError(
            "full-history filter does not reproduce frozen development treatment: "
            f"max_delta={treatment_delta.max():.3g}, mean_delta={treatment_delta.mean():.3g}, "
            f"current_argmax_mismatch={current_mismatch}, h8_argmax_mismatch={h8_mismatch}")
    candidate_h1_values = candidate_h1.to_numpy()
    frozen_h1_values = frozen_h1.loc[common].to_numpy()
    h1_delta = np.abs(candidate_h1_values - frozen_h1_values)
    h1_mismatch = int(np.count_nonzero(
        candidate_h1_values.argmax(axis=1) != frozen_h1_values.argmax(axis=1)))
    if h1_delta.max() > 5e-4 or h1_delta.mean() > 1e-5 or h1_mismatch:
        raise AssertionError(
            "full-history filter does not reproduce frozen development h1: "
            f"max_delta={h1_delta.max():.3g}, mean_delta={h1_delta.mean():.3g}, "
            f"argmax_mismatch={h1_mismatch}")


def build_evaluation_panel(acknowledgement):
    if acknowledgement != UNSEAL_ACKNOWLEDGEMENT:
        raise PermissionError("exact Generation-3 evaluation unseal acknowledgement is required")
    data_config = load_data_config()
    diagnostic_config = load_diagnostic_config()
    root = ROOT / data_config["paths"]["artifact_root"]
    outputs = data_config["outputs"]
    parts = []
    factor_parts = []
    for partition in ("train", "validation", "evaluation"):
        bounds = data_config["partitions"][partition]
        start, end = pd.Timestamp(bounds["start"]), pd.Timestamp(bounds["end"])
        filters = [("date", ">=", start), ("date", "<=", end)]
        vw_part = pd.read_parquet(root / outputs["vw_simple_returns"], filters=filters)
        factor_part = pd.read_parquet(root / outputs["factors"], filters=filters)
        for frame, label in ((vw_part, "returns"), (factor_part, "factors")):
            index = pd.DatetimeIndex(frame.index)
            # Configured bounds are calendar dates; observed panels contain trading dates.
            # The first trading date may therefore follow January 1 (as it does in all three
            # frozen partitions). Require containment and a nearby boundary, not literal equality.
            if (frame.empty or index.min() < start or index.max() > end
                    or (index.min() - start).days > 7 or (end - index.max()).days > 7):
                raise AssertionError(f"{partition} {label} trading-date boundary drift")
        if not vw_part.index.equals(factor_part.index):
            raise AssertionError(f"{partition} return/factor calendar mismatch")
        parts.append(vw_part)
        factor_parts.append(factor_part)
    vw = pd.concat(parts)
    factors = pd.concat(factor_parts)
    vw.index = pd.DatetimeIndex(vw.index, name="date")
    factors.index = pd.DatetimeIndex(factors.index, name="date")
    if not vw.index.equals(factors.index) or list(vw.columns) != INDUSTRIES:
        raise AssertionError("evaluation return/factor panel alignment drift")
    if not vw.index.is_monotonic_increasing or vw.index.has_duplicates:
        raise AssertionError("evaluation panel calendar is not unique and increasing")

    market = factors["market_total_return"]
    risk_free = factors["risk_free_return"]
    macro = _causal_macro(vw.index, diagnostic_config)
    probabilities, stage1_metadata = _fit_and_filter_stage1(
        market, vw, macro, diagnostic_config)
    _verify_development_probabilities(probabilities, stage1_metadata)

    market_features = _common_market_features(vw, market)
    transform = _fit_training_transform(market_features.loc[market_features.index <= TRAIN_END].dropna())
    market_scaled = transform.apply(market_features)
    treatment_daily = probabilities[TREATMENT_COLUMNS].reindex(vw.index, method="ffill")
    h1_daily = probabilities[CONVENTIONAL_H1_COLUMNS].reindex(vw.index, method="ffill")
    current_daily = probabilities.iloc[:, :3].reindex(vw.index, method="ffill")

    decisions = _weekly_calendar(vw.index)
    positions = {date: i for i, date in enumerate(vw.index)}
    usable = [date for date in decisions if date in positions and positions[date] > 0]
    rows = []
    for j, decision in enumerate(usable):
        start = positions[decision]
        signal = vw.index[start - 1]
        end = positions[usable[j + 1]] if j + 1 < len(usable) else len(vw.index)
        fields = (market_scaled.loc[signal].to_numpy(), treatment_daily.loc[signal].to_numpy(),
                  h1_daily.loc[signal].to_numpy())
        if all(np.isfinite(field).all() for field in fields):
            rows.append({"decision": decision, "signal": signal, "start": start, "end": end})
    decision_frame = pd.DataFrame(rows)
    decision_frame["partition"] = np.select(
        [decision_frame["decision"] <= TRAIN_END,
         decision_frame["decision"] <= VALIDATION_END,
         decision_frame["decision"] <= EVALUATION_END],
        ["train", "validation", "evaluation"], default="outside")
    signal_index = pd.DatetimeIndex(decision_frame["signal"])
    panel = {
        "dates": vw.index, "returns": vw.to_numpy(np.float64),
        "rf": risk_free.to_numpy(np.float64), "decisions": decision_frame,
        "train_decisions": np.flatnonzero((decision_frame["partition"] == "train").to_numpy()),
        "validation_decisions": np.flatnonzero((decision_frame["partition"] == "validation").to_numpy()),
        "evaluation_decisions": np.flatnonzero((decision_frame["partition"] == "evaluation").to_numpy()),
        "market_obs": market_scaled.loc[signal_index].to_numpy(np.float32),
        "treatment_obs": treatment_daily.loc[signal_index].to_numpy(np.float32),
        "conventional_h1": h1_daily.loc[signal_index].to_numpy(np.float64),
        "current_probabilities_daily": current_daily.to_numpy(np.float64),
        "starts": decision_frame["start"].to_numpy(int),
        "ends": decision_frame["end"].to_numpy(int),
        "transform": transform, "stage1_meta": stage1_metadata,
        "industries": list(INDUSTRIES),
    }
    if not len(panel["evaluation_decisions"]):
        raise AssertionError("evaluation partition contains no decisions")
    panel["signature"] = panel_signature(panel)
    return panel
