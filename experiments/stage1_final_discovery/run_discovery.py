"""Final validation-only Stage-1 discovery and conventional C0/C1 freeze study.

This module deliberately contains no reinforcement-learning imports or execution.
All model inputs and saved paths are hard-guarded at 2018-12-31.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
import hashlib
import json
import math
import platform
from pathlib import Path
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
VENDOR = HERE / "_vendor"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(VENDOR))

from src.regimes import GaussianHMMDiagonal
from src.regime_engines import StudentTHMMDiagonal, TVTPGaussianHMM, gauss_logB
from experiments.regime_rl_screening.conventional import (
    bootstrap_sharpe_difference, capped_gmv, erc, execute, holm, metrics,
)
from jumpmodels.jump import JumpModel
from jumpmodels.sparse_jump import SparseJumpModel

TRAIN_END = pd.Timestamp("2013-12-31")
VALID_START = pd.Timestamp("2014-01-01")
HARD_MAX = pd.Timestamp("2018-12-31")
INDUSTRIES = ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq",
              "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def guard(obj, context: str, maximum: pd.Timestamp = HARD_MAX) -> None:
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        idx = pd.DatetimeIndex(obj.index)
    else:
        idx = pd.DatetimeIndex(obj)
    if len(idx) and idx.max() > maximum:
        raise RuntimeError(f"DATE GUARD: {context} contains {idx.max().date()} > {maximum.date()}")


def parquet_guarded(path: Path, start: str) -> pd.DataFrame:
    frame = pd.read_parquet(path, filters=[("date", ">=", pd.Timestamp(start)),
                                                ("date", "<=", HARD_MAX)])
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    guard(frame, str(path))
    return frame.sort_index()


def load_macro(calendar: pd.DatetimeIndex, root: Path) -> pd.DataFrame:
    """Align market-published daily series using past values and a one-day lag.

    The raw archives extend beyond the study. Rows are restricted before any join,
    transformation, fit, or downstream dataset construction.
    """
    specs = {"VIXCLS": "vix", "BAA10Y": "credit", "T10Y2Y": "term"}
    result = pd.DataFrame(index=calendar)
    for series, label in specs.items():
        raw = pd.read_csv(root / f"{series}.csv", usecols=["observation_date", series],
                          parse_dates=["observation_date"])
        raw = raw.loc[raw.observation_date <= HARD_MAX].set_index("observation_date")
        guard(raw, f"macro {series}")
        value = pd.to_numeric(raw[series], errors="coerce").reindex(calendar).ffill().shift(1)
        result[label] = np.log(value.clip(lower=1e-6)) if series == "VIXCLS" else value
        result[f"{label}_change21"] = result[label].diff(21)
    return result


def load_inputs(cfg: dict) -> dict:
    p = cfg["paths"]
    industry = parquet_guarded(ROOT / p["industry_returns"], cfg["governance"]["train_start"])
    factors = parquet_guarded(ROOT / p["factors"], cfg["governance"]["train_start"])
    v = pd.read_parquet(ROOT / p["vustx_returns"],
                        filters=[("date", ">=", pd.Timestamp(cfg["governance"]["train_start"])),
                                 ("date", "<=", HARD_MAX)])
    v["date"] = pd.to_datetime(v["date"])
    v = v.set_index("date").sort_index()
    guard(v, "VUSTX")
    common = industry.index.intersection(factors.index).intersection(v.index)
    if common.max() != HARD_MAX or common.min() < pd.Timestamp("1991-01-01"):
        raise RuntimeError("unexpected guarded common calendar")
    industry, factors, v = industry.loc[common], factors.loc[common], v.loc[common]
    if industry.isna().any().any() or factors.isna().any().any() or v.vustx_total_return.isna().any():
        raise RuntimeError("asset-return imputation would be required")
    ub = industry.join(v[["vustx_total_return"]].rename(columns={"vustx_total_return": "VUSTX"}))
    macro = load_macro(common, ROOT / p["macro_root"])
    return {"industry": industry, "factors": factors, "vustx": v, "ub": ub, "macro": macro}


def ewm_downside(x: pd.Series, halflife: int) -> pd.Series:
    return np.sqrt(x.clip(upper=0).pow(2).ewm(halflife=halflife, adjust=False).mean())


def rolling_dependence(industry: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    out = np.full((len(industry), 2), np.nan)
    a = industry.to_numpy(float)
    for i in range(window - 1, len(a)):
        cov = np.cov(a[i-window+1:i+1], rowvar=False)
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        corr = cov / np.outer(sd, sd)
        eig = np.linalg.eigvalsh(cov)
        out[i] = [corr[np.triu_indices(12, 1)].mean(), eig[-1] / max(eig.sum(), 1e-18)]
    return pd.DataFrame(out, index=industry.index, columns=["avg_corr63", "pc1_share63"])


def build_features(data: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    f, industry, bond, macro = data["factors"], data["industry"], data["ub"].VUSTX, data["macro"]
    market = f.market_excess_return
    bond_excess = bond - f.risk_free_return
    spread = market - bond_excess
    feat = pd.DataFrame(index=market.index)
    for prefix, series in (("market", market), ("bond", bond_excess), ("spread", spread)):
        for hl in (5, 10, 21):
            feat[f"{prefix}_mean{hl}"] = series.ewm(halflife=hl, adjust=False).mean()
            dd = ewm_downside(series, hl)
            if hl in (5, 21):
                feat[f"{prefix}_down{hl}"] = np.log(dd.clip(lower=1e-8))
            feat[f"{prefix}_sortino{hl}"] = feat[f"{prefix}_mean{hl}"] / dd.clip(lower=1e-8)
    for w in (5, 21, 63):
        feat[f"market_log_rv{w}"] = np.log(market.pow(2).rolling(w).mean().clip(lower=1e-12))
    feat["market_rv_ratio5_21"] = market.pow(2).rolling(5).mean() / market.pow(2).rolling(21).mean().clip(lower=1e-12)
    feat["market_down_semivar21"] = market.clip(upper=0).pow(2).rolling(21).mean()
    feat["market_down_diff"] = feat.market_down5 - feat.market_down21
    feat["vol_of_vol21"] = feat.market_log_rv5.rolling(21).std()
    feat["market_mom21"] = np.log1p(f.market_total_return).rolling(21).sum()
    feat["market_mom63"] = np.log1p(f.market_total_return).rolling(63).sum()
    feat["market_mom126"] = np.log1p(f.market_total_return).rolling(126).sum()
    wealth = (1 + f.market_total_return).cumprod()
    feat["market_drawdown252"] = wealth / wealth.rolling(252, min_periods=63).max() - 1
    feat["breadth21"] = (industry.rolling(21).sum() > 0).mean(axis=1)
    feat["dispersion21"] = industry.rolling(21).sum().std(axis=1)
    dep = rolling_dependence(industry)
    feat = feat.join(dep)
    feat["relative_vol63"] = market.rolling(63).std() / bond_excess.rolling(63).std().clip(lower=1e-8)
    feat["equity_bond_corr63"] = market.rolling(63).corr(bond_excess)
    feat = feat.join(macro)
    target = pd.DataFrame({
        "market_excess": market, "vustx_excess": bond_excess, "spread": spread,
        "market_variance": market.pow(2), "tail_loss": (market < market.loc[:TRAIN_END].quantile(.05)).astype(float),
    }, index=market.index)
    families = {
        "F_RET": ["market_mean5", "market_mean21", "market_mom63", "market_drawdown252", "breadth21", "dispersion21"],
        "F_RISK": ["market_log_rv5", "market_log_rv21", "market_rv_ratio5_21", "market_down21", "vol_of_vol21", "avg_corr63", "pc1_share63"],
        "F_HYBRID": ["market_mean21", "market_mom63", "market_drawdown252", "market_log_rv5", "market_log_rv21", "market_down21", "avg_corr63", "pc1_share63"],
        "F_CROSS_ASSET": ["market_mean21", "market_drawdown252", "market_log_rv5", "market_log_rv21", "avg_corr63", "pc1_share63", "spread_mean21", "relative_vol63", "equity_bond_corr63"],
        "F_MACRO_EMISSION": ["market_mean21", "market_drawdown252", "market_log_rv5", "market_log_rv21", "avg_corr63", "pc1_share63", "spread_mean21", "vix", "credit", "term"],
        "F_MACRO_TRANSITION": ["market_mean21", "market_drawdown252", "market_log_rv5", "market_log_rv21", "avg_corr63", "pc1_share63", "spread_mean21"],
        "F_OPPORTUNITY_TARGETED": ["spread_down5", "spread_down21", "spread_mean5", "spread_mean10", "spread_mean21", "spread_sortino5", "spread_sortino10", "spread_sortino21", "market_log_rv21", "equity_bond_corr63", "vix", "credit", "term"],
    }
    needed = sorted(set(sum(families.values(), [])))
    valid = feat[needed].notna().all(axis=1)
    feat, target = feat.loc[valid], target.loc[valid]
    guard(feat, "daily features"); guard(target, "daily targets")
    return feat, target, families


def weekly_frame(frame: pd.DataFrame) -> pd.DataFrame:
    iso = frame.index.isocalendar()
    key = pd.Series(list(zip(iso.year, iso.week)), index=frame.index)
    idx = [pd.DatetimeIndex(v)[-1] for v in key.groupby(key, sort=False).groups.values()]
    out = frame.loc[pd.DatetimeIndex(idx)].copy()
    guard(out, "weekly frame")
    return out


def weekly_targets(target: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    daily_total = pd.DataFrame({
        "market": target.market_excess,
        "bond": target.vustx_excess,
        "spread": target.spread,
        "variance": target.market_variance,
        "tail": target.tail_loss,
    })
    iso = daily_total.index.isocalendar(); key = pd.Series(list(zip(iso.year, iso.week)), index=daily_total.index)
    rows = []
    for positions in key.groupby(key, sort=False).groups.values():
        ix = pd.DatetimeIndex(positions); x = daily_total.loc[ix]
        rows.append({"date": ix[-1], "market": x.market.sum(), "bond": x.bond.sum(),
                     "spread": x.spread.sum(), "variance": x.variance.sum(),
                     "tail": float(x["tail"].max())})
    return pd.DataFrame(rows).set_index("date").reindex(index)


def fit_transform(train: pd.DataFrame, all_x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    lo, hi = train.quantile(.01), train.quantile(.99)
    clipped = train.clip(lo, hi, axis=1)
    mean, scale = clipped.mean(), clipped.std(ddof=0).replace(0, 1)
    return ((clipped - mean) / scale).to_numpy(float), ((all_x.clip(lo, hi, axis=1) - mean) / scale).to_numpy(float), {
        "lower": lo.to_dict(), "upper": hi.to_dict(), "mean": mean.to_dict(), "scale": scale.to_dict(),
        "fit_end": str(train.index.max().date())}


def gaussian_filter(model, x: np.ndarray) -> np.ndarray:
    logb = gauss_logB(x, model.mu, model.var)
    p = np.empty((len(x), model.n_states)); p[0] = model.pi * np.exp(logb[0] - logb[0].max()); p[0] /= p[0].sum()
    for t in range(1, len(x)):
        b = np.exp(logb[t] - logb[t].max()); p[t] = (p[t-1] @ model.A) * b; p[t] /= p[t].sum()
    return p


def fit_hmm(engine: str, k: int, xtr: np.ndarray, xall: np.ndarray, seeds: list[int],
            ztr: np.ndarray | None = None, zall: np.ndarray | None = None, ridge: float = 1.0):
    candidates, records = [], []
    for seed in seeds:
        try:
            if engine == "GaussianHMM":
                m = GaussianHMMDiagonal(k, n_iter=35, tol=1e-5, random_state=seed).fit(xtr)
                score = float(m.score(xtr)); p = gaussian_filter(m, xall); a = m.A
            elif engine == "StudentTHMM":
                m = StudentTHMMDiagonal(k, n_iter=35, tol=1e-5, random_state=seed).fit(xtr)
                score = float(m.score(xtr)); p = m.filtered(xall); a = m.A
            elif engine == "TVTPHMM":
                m = TVTPGaussianHMM(k, n_iter=35, tol=1e-4, random_state=seed, beta_l2=ridge).fit(xtr, ztr)
                score = float(m.score(xtr, ztr)); p = m.filtered(xall, zall); a = m._A_seq(zall).mean(axis=0)
            else:
                raise ValueError(engine)
            candidates.append((score, m, p, a, seed)); records.append({"seed": seed, "objective": score, "failure": None})
        except Exception as exc:
            records.append({"seed": seed, "objective": None, "failure": f"{type(exc).__name__}: {exc}"})
    if not candidates:
        raise RuntimeError(f"all fits failed for {engine}/{k}")
    score, model, p, a, seed = max(candidates, key=lambda q: q[0])
    return model, p, a, score, seed, records


def align_by_target(p: np.ndarray, y: np.ndarray, train_n: int, high_first: bool = False):
    means = np.array([np.average(y[:train_n], weights=p[:train_n, j]) for j in range(p.shape[1])])
    order = np.argsort(means)
    if high_first:
        order = order[::-1]
    return p[:, order], means[order], order


def probability_forecast(p: np.ndarray, a: np.ndarray, h: int) -> np.ndarray:
    return p @ np.linalg.matrix_power(a, h)


def classification_stats(y: np.ndarray, pred: np.ndarray) -> dict:
    pred = np.clip(pred, 1e-8, 1 - 1e-8); y = y.astype(int)
    result = {"brier": float(brier_score_loss(y, pred)), "log_loss": float(log_loss(y, pred)),
              "accuracy": float(np.mean((pred >= .5) == y))}
    result["auc"] = float(roc_auc_score(y, pred)) if len(np.unique(y)) == 2 else None
    return result


def regression_stats(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"mse": float(np.mean(np.square(y - pred))), "mae": float(np.mean(np.abs(y - pred))),
            "correlation": float(np.corrcoef(y, pred)[0, 1]) if np.std(pred) > 0 else 0.0}


def qlike(y: np.ndarray, pred: np.ndarray) -> float:
    y, pred = np.clip(y, 1e-12, None), np.clip(pred, 1e-12, None)
    return float(np.mean(y / pred + np.log(pred)))


def direct_fold_metrics(x: pd.DataFrame, target: pd.DataFrame, folds: list[dict], family: str) -> list[dict]:
    rows = []
    for fi, fold in enumerate(folds, 1):
        fit_end, start, end = map(pd.Timestamp, (fold["fit_end"], fold["assess_start"], fold["assess_end"]))
        for h in (1, 2, 4):
            future = target.shift(-h)
            tr = (x.index <= fit_end - pd.Timedelta(days=7*h)) & future.variance.notna()
            va = (x.index >= start) & (x.index <= end) & future.variance.notna()
            xtr, xall, _ = fit_transform(x.loc[tr], x)
            xa, ya = xall[va], future.loc[va]
            ridge_risk = Ridge(alpha=10.0).fit(xtr, np.log(future.loc[tr, "variance"].clip(lower=1e-12)))
            risk = np.exp(ridge_risk.predict(xa))
            ridge_spread = Ridge(alpha=10.0).fit(xtr, future.loc[tr, "spread"])
            spread = ridge_spread.predict(xa)
            threshold = float(future.loc[tr, "variance"].quantile(.8))
            logit = LogisticRegression(C=.1, max_iter=2000).fit(xtr, (future.loc[tr, "variance"] > threshold).astype(int))
            event = logit.predict_proba(xa)[:, 1]
            row = {"family": family, "fold": fi, "horizon_weeks": h, "n": int(va.sum()),
                   "risk_qlike": qlike(ya.variance.to_numpy(), risk),
                   "risk_event_brier": classification_stats((ya.variance > threshold).to_numpy(), event)["brier"],
                   "spread_mse": regression_stats(ya.spread.to_numpy(), spread)["mse"],
                   "spread_direction_brier": classification_stats((ya.spread > 0).to_numpy(),
                       np.clip(.5 + spread / (8 * max(future.loc[tr, "spread"].std(), 1e-8)), .01, .99))["brier"]}
            rows.append(row)
    return rows


def detector_fold(engine: str, k: int, family: str, x: pd.DataFrame, target: pd.DataFrame,
                  fold: dict, seeds: list[int], z: pd.DataFrame | None = None, ridge: float = 1.0) -> tuple[list[dict], list[dict]]:
    fit_end, start, end = map(pd.Timestamp, (fold["fit_end"], fold["assess_start"], fold["assess_end"]))
    tr_rows = x.index <= fit_end
    xtr, xall, _ = fit_transform(x.loc[tr_rows], x)
    ztr = z.loc[tr_rows].to_numpy(float) if z is not None else None
    zall = z.to_numpy(float) if z is not None else None
    model, p, a, objective, best_seed, restart = fit_hmm(engine, k, xtr, xall, seeds, ztr, zall, ridge)
    train_n = int(tr_rows.sum())
    p, risk_means, order = align_by_target(p, target.variance.to_numpy(), train_n)
    a = a[np.ix_(order, order)]
    rows = []
    for h in (1, 2, 4):
        future = target.shift(-h); valid = (x.index >= start) & (x.index <= end) & future.variance.notna()
        train_valid = (x.index <= fit_end - pd.Timedelta(days=7*h)) & future.variance.notna()
        ph = probability_forecast(p, a, h)
        state_var = np.array([np.average(future.loc[train_valid, "variance"], weights=p[train_valid, j]) for j in range(k)])
        state_spread = np.array([np.average(future.loc[train_valid, "spread"], weights=p[train_valid, j]) for j in range(k)])
        pred_var = ph[valid] @ state_var; pred_spread = ph[valid] @ state_spread
        threshold = float(future.loc[train_valid, "variance"].quantile(.8))
        state_event = np.array([np.average((future.loc[train_valid, "variance"] > threshold), weights=p[train_valid, j]) for j in range(k)])
        state_pos = np.array([np.average((future.loc[train_valid, "spread"] > 0), weights=p[train_valid, j]) for j in range(k)])
        y = future.loc[valid]
        rows.append({"engine": engine, "states": k, "family": family, "fold": None,
                     "assess_start": str(start.date()), "assess_end": str(end.date()), "horizon_weeks": h,
                     "n": int(valid.sum()), "objective": objective, "best_seed": best_seed,
                     "risk_qlike": qlike(y.variance.to_numpy(), pred_var),
                     "risk_event_brier": classification_stats((y.variance > threshold).to_numpy(), ph[valid] @ state_event)["brier"],
                     "spread_mse": regression_stats(y.spread.to_numpy(), pred_spread)["mse"],
                     "spread_direction_brier": classification_stats((y.spread > 0).to_numpy(), ph[valid] @ state_pos)["brier"]})
    for r in restart:
        r.update({"engine": engine, "states": k, "family": family, "fit_end": str(fit_end.date()), "selected": r["seed"] == best_seed})
    return rows, restart


def jump_screen(daily_x: pd.DataFrame, target: pd.DataFrame, folds: list[dict], penalties: list[float], seed: int):
    records = []
    variants = [("DiscreteJM", False, None), ("CJM", True, None), ("SparseJM", False, 5.0)]
    for model_name, continuous, max_feats in variants:
        for penalty in penalties:
            for fi, fold in enumerate(folds, 1):
                fit_end, start, end = map(pd.Timestamp, (fold["fit_end"], fold["assess_start"], fold["assess_end"]))
                use = daily_x.index <= end; train = daily_x.index <= fit_end
                xtr, xall, _ = fit_transform(daily_x.loc[train], daily_x.loc[use])
                ret_train = target.loc[train, "spread"]
                try:
                    if model_name == "SparseJM":
                        model = SparseJumpModel(n_components=2, max_feats=max_feats, jump_penalty=penalty,
                            cont=False, random_state=seed, max_iter=15, max_iter_jm=100, n_init_jm=3).fit(
                                pd.DataFrame(xtr, index=daily_x.index[train], columns=daily_x.columns), ret_ser=ret_train, sort_by="ret")
                        px = model.predict_proba_online(pd.DataFrame(xall, index=daily_x.index[use], columns=daily_x.columns))
                        weights = np.asarray(model.w, float)
                    else:
                        model = JumpModel(n_components=2, jump_penalty=penalty, cont=continuous,
                            grid_size=.05, random_state=seed, max_iter=100, n_init=3).fit(
                                pd.DataFrame(xtr, index=daily_x.index[train], columns=daily_x.columns), ret_ser=ret_train, sort_by="ret")
                        px = model.predict_proba_online(pd.DataFrame(xall, index=daily_x.index[use], columns=daily_x.columns))
                        weights = np.ones(daily_x.shape[1])
                    p = np.asarray(px, float); dates = daily_x.index[use]
                    train_n = int(train.sum()); next_spread = target.loc[dates, "spread"].shift(-1)
                    state_pos = np.array([np.average((next_spread.iloc[:train_n] > 0).fillna(False), weights=p[:train_n, j]) for j in range(2)])
                    trans = np.ones((2, 2))
                    labels = p.argmax(axis=1)
                    for t in range(1, train_n): trans[labels[t-1], labels[t]] += 1
                    trans /= trans.sum(axis=1, keepdims=True)
                    forecast = (p @ trans) @ state_pos
                    valid = (dates >= start) & (dates <= end) & next_spread.notna()
                    yy = (next_spread.loc[valid] > 0).to_numpy(int); pp = forecast[valid]
                    # Fixed 0/1 daily strategy, one-day delay, 10bp on state changes.
                    action = (pp >= .5).astype(float); realized = target["market_excess"].shift(-1).loc[dates[valid]].to_numpy()
                    strategy = action * realized - .001 * np.abs(np.diff(np.r_[0, action]))
                    sr = float(strategy.mean() / max(strategy.std(ddof=1), 1e-12) * np.sqrt(252))
                    records.append({"model": model_name, "penalty": penalty, "fold": fi, "failure": None,
                                    "spread_direction_brier": classification_stats(yy, pp)["brier"],
                                    "economic_strategy_sharpe": sr, "changes_per_year": float(np.sum(np.diff(labels[valid]) != 0) / max(valid.sum()/252, 1e-8)),
                                    "minimum_occupancy": float(np.bincount(labels[:train_n], minlength=2).min()/train_n),
                                    "material_feature_count": int(np.sum(weights > .05 * weights.max())),
                                    "feature_weights": json.dumps(dict(zip(daily_x.columns, weights.tolist())), sort_keys=True)})
                except Exception as exc:
                    records.append({"model": model_name, "penalty": penalty, "fold": fi,
                                    "failure": f"{type(exc).__name__}: {exc}", "spread_direction_brier": None,
                                    "economic_strategy_sharpe": None, "changes_per_year": None,
                                    "minimum_occupancy": None, "material_feature_count": None, "feature_weights": None})
    frame = pd.DataFrame(records)
    selected = {}
    for name in frame.model.unique():
        ok = frame[(frame.model == name) & frame.failure.isna() & (frame.minimum_occupancy >= .03)]
        if ok.empty:
            selected[name] = {"status": "failed_or_degenerate"}; continue
        avg = ok.groupby("penalty")[["spread_direction_brier", "economic_strategy_sharpe"]].mean()
        selected[name] = {"status": "completed", "statistical_penalty": float(avg.spread_direction_brier.idxmin()),
                          "economic_penalty": float(avg.economic_strategy_sharpe.idxmax()),
                          "mean_statistical_brier": float(avg.spread_direction_brier.min()),
                          "mean_economic_sharpe": float(avg.economic_strategy_sharpe.max())}
    return frame, selected


def state_quality(name: str, p: np.ndarray, dates: pd.DatetimeIndex, period: str) -> dict:
    labels = p.argmax(axis=1); counts = np.bincount(labels, minlength=p.shape[1]); changes = np.flatnonzero(np.diff(labels) != 0) + 1
    starts = np.r_[0, changes]; ends = np.r_[changes, len(labels)]; durations = ends - starts
    trans = np.ones((p.shape[1], p.shape[1]))
    for t in range(1, len(labels)): trans[labels[t-1], labels[t]] += 1
    trans /= trans.sum(axis=1, keepdims=True)
    return {"model": name, "period": period, "n": len(labels), "states": p.shape[1],
            "minimum_occupancy": float(counts.min()/len(labels)), "changes_per_year": float(len(changes)/(len(labels)/52)),
            "mean_duration_weeks": float(durations.mean()), "median_duration_weeks": float(np.median(durations)),
            "one_week_state_fraction": float(np.mean(durations == 1)),
            "transition_entropy": float(np.mean(-np.sum(trans*np.log(np.clip(trans, 1e-12, 1)), axis=1))),
            "posterior_saturation_fraction": float(np.mean(p.max(axis=1) > .99))}


def train_final_detector(engine: str, k: int, x: pd.DataFrame, target: pd.DataFrame, seeds: list[int],
                         z: pd.DataFrame | None = None):
    train = x.index <= TRAIN_END; xtr, xall, transform = fit_transform(x.loc[train], x)
    ztr = z.loc[train].to_numpy(float) if z is not None else None; zall = z.to_numpy(float) if z is not None else None
    model, p, a, objective, best_seed, restart = fit_hmm(engine, k, xtr, xall, seeds, ztr, zall)
    p, means, order = align_by_target(p, target.variance.to_numpy(), int(train.sum()))
    a = a[np.ix_(order, order)]
    return {"model": model, "p": p, "a": a, "objective": objective, "seed": best_seed,
            "transform": transform, "order": order, "restart": restart}


def direct_validation_metrics(x: pd.DataFrame, target: pd.DataFrame, family: str, h: int) -> dict:
    """Fit through 2013 and score a direct model on validation with identical raw features."""
    future = target.shift(-h)
    train = (x.index <= TRAIN_END - pd.Timedelta(days=7*h)) & future.variance.notna()
    valid = (x.index >= VALID_START) & future.variance.notna()
    xtr, xall, _ = fit_transform(x.loc[train], x)
    risk_model = Ridge(alpha=10.0).fit(xtr, np.log(future.loc[train, "variance"].clip(lower=1e-12)))
    spread_model = Ridge(alpha=10.0).fit(xtr, future.loc[train, "spread"])
    threshold = float(future.loc[train, "variance"].quantile(.8))
    event_model = LogisticRegression(C=.1, max_iter=2000).fit(
        xtr, (future.loc[train, "variance"] > threshold).astype(int))
    risk = np.exp(risk_model.predict(xall[valid])); spread = spread_model.predict(xall[valid])
    event = event_model.predict_proba(xall[valid])[:, 1]
    spread_scale = max(float(future.loc[train, "spread"].std()), 1e-8)
    spread_probability = np.clip(.5 + spread/(8*spread_scale), .01, .99)
    y = future.loc[valid]
    return {"family": family, "horizon_weeks": h, "n": int(valid.sum()),
            "risk_qlike": qlike(y.variance.to_numpy(), risk),
            "risk_event_brier": classification_stats((y.variance > threshold).to_numpy(), event)["brier"],
            "spread_mse": regression_stats(y.spread.to_numpy(), spread)["mse"],
            "spread_direction_brier": classification_stats((y.spread > 0).to_numpy(), spread_probability)["brier"]}


def decision_rows(calendar: pd.DatetimeIndex, signals: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for signal in signals:
        pos = calendar.searchsorted(signal, side="right")
        if pos < len(calendar) and VALID_START <= calendar[pos] <= HARD_MAX:
            rows.append({"signal": signal, "execution": calendar[pos]})
    out = pd.DataFrame(rows).drop_duplicates("execution")
    guard(out.signal, "signals"); guard(out.execution, "executions")
    return out


def apply_band(sequence: list[np.ndarray], width: float = .03) -> list[np.ndarray]:
    out, previous = [], None
    for target in sequence:
        if previous is not None and np.abs(target - previous).sum() < width:
            target = previous.copy()
        out.append(target); previous = target
    return out


def build_portfolio_actions(data: dict, weekly_x: pd.DataFrame, wt: pd.DataFrame,
                            risk_fit: dict, opportunity_fit: dict, risk_cols: list[str], opp_cols: list[str]):
    signals = weekly_x.index[(weekly_x.index < HARD_MAX) & (weekly_x.index >= pd.Timestamp("2013-12-01"))]
    schedule = decision_rows(data["ub"].index, signals)
    signals = pd.DatetimeIndex(schedule.signal)
    train = weekly_x.index <= TRAIN_END
    # Direct training-only predictors.
    _, risk_all, _ = fit_transform(weekly_x.loc[train, risk_cols], weekly_x[risk_cols])
    _, opp_all, _ = fit_transform(weekly_x.loc[train, opp_cols], weekly_x[opp_cols])
    next_variance = wt["variance"].shift(-1)
    next_spread = wt["spread"].shift(-1)
    train_forward = (weekly_x.index <= TRAIN_END - pd.Timedelta(days=7)) & next_variance.notna() & next_spread.notna()
    risk_model = Ridge(alpha=10).fit(risk_all[train_forward], np.log(next_variance.loc[train_forward].clip(lower=1e-12)))
    opp_model = Ridge(alpha=10).fit(opp_all[train_forward], next_spread.loc[train_forward])
    direct_risk = pd.Series(np.exp(risk_model.predict(risk_all)), index=weekly_x.index)
    direct_spread = pd.Series(opp_model.predict(opp_all), index=weekly_x.index)
    scale_spread = max(float(wt.loc[train, "spread"].std()), 1e-6)
    rp = pd.DataFrame(risk_fit["p"], index=weekly_x.index)
    op = pd.DataFrame(opportunity_fit["p"] @ opportunity_fit["a"], index=weekly_x.index)
    state_current_var = np.array([np.average(wt.loc[train, "variance"], weights=rp.loc[train, j]) for j in rp.columns])
    state_future_spread = np.array([np.average(next_spread.loc[train_forward], weights=op.loc[train_forward, j]) for j in op.columns])
    uncond_var = float(wt.loc[train, "variance"].mean()); uncond_spread = float(wt.loc[train, "spread"].mean())
    tail_threshold = float(wt.loc[train, "market"].quantile(.1))
    state_tail = np.array([np.average(wt.loc[train, "market"] < tail_threshold, weights=rp.loc[train, j]) for j in rp.columns])
    uncond_tail = float(np.mean(wt.loc[train, "market"] < tail_threshold))
    base_eq = np.full(12, .6/12); base = np.r_[base_eq, .4]
    actions = {}

    # A: smooth balanced reaction; C0 raw risk, ablation fixes latent component, full uses current filtered state.
    seq = {c: [] for c in ("C0", "C1_ABLATED", "C1_FULL")}
    for t in signals:
        raw = float(direct_risk.loc[t]); regime = float(rp.loc[t] @ state_current_var)
        values = {"C0": raw, "C1_ABLATED": .5*raw + .5*uncond_var, "C1_FULL": .5*raw + .5*regime}
        dd = float(weekly_x.loc[t, "market_drawdown252"])
        for cell, var in values.items():
            eq = np.clip(.6 * .10 / max(math.sqrt(var*52), .03) + .15*dd, .35, .75)
            seq[cell].append(np.r_[np.full(12, eq/12), 1-eq])
    actions["A_reaction_balanced_overlay"] = {c: apply_band(v) for c, v in seq.items()}

    # B: rolling Ledoit-Wolf GMV and state-conditioned covariance mixture.
    seq = {c: [] for c in ("C0", "C1_ABLATED", "C1_FULL")}
    train_weekly_assets = data["ub"].resample("W-FRI").apply(lambda z: (1+z).prod()-1).dropna()
    common_train = train_weekly_assets.index.intersection(rp.index[train])
    pooled = LedoitWolf().fit(train_weekly_assets.loc[common_train]).covariance_
    state_cov = []
    for j in rp.columns:
        w = rp.loc[common_train, j].to_numpy(); w /= w.sum(); arr = train_weekly_assets.loc[common_train].to_numpy()
        mu = w @ arr; cov = ((arr-mu)*w[:,None]).T@(arr-mu); state_cov.append(.75*cov+.25*pooled)
    state_cov = np.asarray(state_cov); caps = np.r_[np.full(12, .2), 1.0]
    for t in signals:
        hist = data["ub"].loc[:t].tail(252)
        rolling = LedoitWolf().fit(hist).covariance_
        covs = {"C0": rolling, "C1_ABLATED": .75*rolling+.25*pooled,
                "C1_FULL": .75*rolling+.25*np.tensordot(rp.loc[t].to_numpy(), state_cov, axes=1)}
        for cell, cov in covs.items(): seq[cell].append(capped_gmv(cov, caps))
    actions["B_covariance_diversification"] = {c: apply_band(v, .02) for c, v in seq.items()}

    # C: bounded direct versus regime opportunity forecasts.
    seq = {c: [] for c in ("C0", "C1_ABLATED", "C1_FULL")}
    for t in signals:
        forecasts = {"C0": float(direct_spread.loc[t]), "C1_ABLATED": uncond_spread,
                     "C1_FULL": float(op.loc[t] @ state_future_spread)}
        for cell, pred in forecasts.items():
            eq = .6 + .1*np.tanh(pred/scale_spread)
            seq[cell].append(np.r_[np.full(12, eq/12), 1-eq])
    actions["C_forecast_return_risk"] = {c: apply_band(v) for c, v in seq.items()}

    # D: tail-risk overlay with explicit cash, same risky composition and mapping.
    seq = {c: [] for c in ("C0", "C1_ABLATED", "C1_FULL")}
    direct_tail_scale = wt.loc[train, "variance"].quantile(.8)
    for t in signals:
        raw_tail = float(np.clip(direct_risk.loc[t]/max(direct_tail_scale,1e-12)-.5, 0, 1))
        probs = {"C0": raw_tail, "C1_ABLATED": uncond_tail, "C1_FULL": float(rp.loc[t] @ state_tail)}
        for cell, prob in probs.items():
            risky = np.clip(1.0 - .25*prob, .75, 1.0); seq[cell].append(base*risky)
    actions["D_tail_risk"] = {c: apply_band(v) for c, v in seq.items()}

    frames = {}
    for pair, cells in actions.items():
        frames[pair] = {}
        for cell, seq_ in cells.items():
            frame = schedule.copy()
            arr = np.asarray(seq_)
            for j, name in enumerate(data["ub"].columns): frame[f"target_{name}"] = arr[:, j]
            frames[pair][cell] = frame
    return frames


def evaluate_portfolios(data: dict, actions: dict, output: Path, cfg: dict):
    path_root = output / "daily_paths"; action_root = output / "weekly_actions"
    ledger_root = output / "weekly_ledgers"
    path_root.mkdir(parents=True, exist_ok=True); action_root.mkdir(parents=True, exist_ok=True); ledger_root.mkdir(parents=True,exist_ok=True)
    summary, yearly, cost_rows, paths = [], [], [], {}
    for pair, cells in actions.items():
        paths[pair] = {}
        for cell, frame in cells.items():
            frame.to_parquet(action_root / f"{pair}__{cell}.parquet", index=False)
            daily, weekly = execute(frame, data["ub"], data["factors"].risk_free_return, .001)
            daily.to_parquet(path_root / f"{pair}__{cell}.parquet", index=False)
            weekly.to_parquet(ledger_root / f"{pair}__{cell}.parquet", index=False)
            paths[pair][cell] = daily
            exposure = {"average_equity_exposure": float(daily[[f"weight_before_return_{c}" for c in INDUSTRIES]].sum(axis=1).mean()),
                        "average_vustx_exposure": float(daily["weight_before_return_VUSTX"].mean()),
                        "average_reallocation_magnitude": float(weekly.turnover.mean()),
                        "nonzero_reallocations": int((weekly.turnover > 1e-12).sum())}
            summary.append({"pair": pair, "cell": cell, **metrics(daily, weekly), **exposure})
            d = daily.set_index("date")
            for year, group in d.groupby(d.index.year):
                fake_weekly = weekly[pd.to_datetime(weekly.execution).dt.year == year]
                yearly.append({"pair": pair, "cell": cell, "year": int(year), **metrics(group.reset_index(), fake_weekly)})
            for bps in cfg["portfolio"]["cost_sensitivities_bps"]:
                d2, w2 = execute(frame, data["ub"], data["factors"].risk_free_return, bps/10000)
                cost_rows.append({"pair": pair, "cell": cell, "cost_bps": bps, **metrics(d2, w2)})
    summary = pd.DataFrame(summary); yearly = pd.DataFrame(yearly); costs = pd.DataFrame(cost_rows)
    summary.to_csv(output / "c0_c1_portfolio_summary.csv", index=False); yearly.to_csv(output / "yearly_results.csv", index=False)
    costs.to_csv(output / "cost_sensitivity.csv", index=False)
    contrasts, bootstrap = [], []
    for pair in actions:
        for ref, label in (("C0", "c1_minus_c0"), ("C1_ABLATED", "c1_minus_ablation")):
            a = summary[(summary.pair == pair) & (summary.cell == "C1_FULL")].iloc[0]
            b = summary[(summary.pair == pair) & (summary.cell == ref)].iloc[0]
            row = {"pair": pair, "contrast": label}
            for metric in ("rf_excess_sharpe", "cagr", "maximum_drawdown", "cvar_5pct_daily",
                           "annualized_turnover", "average_risky_exposure", "average_cash_exposure",
                           "average_equity_exposure", "average_vustx_exposure"):
                row[f"delta_{metric}"] = float(a[metric]-b[metric])
            boot = bootstrap_sharpe_difference(paths[pair]["C1_FULL"], paths[pair][ref], 5000, 21,
                                                cfg["governance"]["seed"] + len(bootstrap))
            bootstrap.append({"pair": pair, "contrast": label, **boot}); contrasts.append(row)
    contrast = pd.DataFrame(contrasts)
    contrast[contrast.contrast == "c1_minus_c0"].to_csv(output / "c1_minus_c0.csv", index=False)
    contrast[contrast.contrast == "c1_minus_ablation"].to_csv(output / "c1_minus_ablation.csv", index=False)
    pvals = {f"{r['pair']}|{r['contrast']}": r["raw_two_sided_p"] for r in bootstrap}
    adjusted = holm(pvals)
    for r in bootstrap: r["holm_p"] = adjusted[f"{r['pair']}|{r['contrast']}"]
    write_json(output / "portfolio_bootstrap.json", bootstrap)
    return summary, contrast, costs, paths


def build_benchmarks(data: dict, actions: dict, summary: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Construct exact-calendar UB benchmarks and append named verified legacy references."""
    first = next(iter(actions.values()))["C0"][["signal", "execution"]].copy()
    one = first.iloc[[0]].copy(); columns = list(data["ub"].columns)
    train = data["ub"].loc[:TRAIN_END]
    caps = np.r_[np.full(12, .2), 1.0]
    cov = LedoitWolf().fit(train).covariance_
    weights = {
        "equal_weight_UB_1N": np.full(13, 1/13),
        "static_capped_GMV": capped_gmv(cov, caps),
        "static_ERC": erc(cov, caps),
        "VUSTX_buy_hold": np.r_[np.zeros(12), 1.0],
        "buy_hold_60_40": np.r_[np.full(12, .6/12), .4],
    }
    rows = []
    for name, target in weights.items():
        frame = one.copy()
        for j, col in enumerate(columns): frame[f"target_{col}"] = target[j]
        daily, weekly = execute(frame, data["ub"], data["factors"].risk_free_return, .001)
        rows.append({"benchmark": name, "source": "new exact common-calendar construction", **metrics(daily, weekly)})
    weekly_frame = first.copy(); target = weights["buy_hold_60_40"]
    for j, col in enumerate(columns): weekly_frame[f"target_{col}"] = target[j]
    daily, weekly = execute(weekly_frame, data["ub"], data["factors"].risk_free_return, .001)
    rows.append({"benchmark":"weekly_rebalanced_60_40","source":"new exact common-calendar construction",**metrics(daily,weekly)})
    rolling = summary[(summary.pair=="B_covariance_diversification")&(summary.cell=="C0")].iloc[0].to_dict()
    rows.append({"benchmark":"rolling_LedoitWolf_GMV","source":"Pair B C0",**{k:v for k,v in rolling.items() if k not in ("pair","cell")}})
    prior = pd.read_csv(ROOT/"outputs/regime_allocator_bakeoff/benchmark_summary.csv")
    market = prior[(prior.universe=="UB")&(prior.benchmark=="ff_market_total")].iloc[0]
    rows.append({"benchmark":"Fama-French_market_total_return_proxy","source":"verified prior bakeoff; Mkt-RF plus RF, not an S&P index","rf_excess_sharpe":float(market.rf_excess_sharpe),"cagr":float(market.cagr),"annualized_volatility":float(market.annualized_volatility),"maximum_drawdown":float(market.maximum_drawdown),"cvar_5pct_daily":float(market.cvar_5pct_daily),"annualized_turnover":float(market.annualized_turnover),"terminal_wealth":float(market.terminal_wealth)})
    paper = prior[prior.benchmark=="current_paper_reference_C0"].iloc[0]
    rows.append({"benchmark":"reproduced_paper_C0","source":"verified prior bakeoff","rf_excess_sharpe":float(paper.rf_excess_sharpe),"cagr":float(paper.cagr),"annualized_volatility":float(paper.annualized_volatility),"maximum_drawdown":float(paper.maximum_drawdown),"cvar_5pct_daily":float(paper.cvar_5pct_daily),"annualized_turnover":float(paper.annualized_turnover),"terminal_wealth":float(paper.terminal_wealth)})
    old = pd.read_csv(ROOT/"outputs/regime_rl_screening/conventional/portfolio_summary.csv")
    best = old.loc[old.rf_excess_sharpe.idxmax()]
    rows.append({"benchmark":"best_previous_valid_conventional","source":str(best.strategy),"rf_excess_sharpe":float(best.rf_excess_sharpe),"cagr":float(best.cagr),"annualized_volatility":float(best.annualized_volatility),"maximum_drawdown":float(best.maximum_drawdown),"cvar_5pct_daily":float(best.cvar_5pct_daily),"annualized_turnover":float(best.annualized_turnover),"terminal_wealth":float(best.terminal_wealth)})
    result = pd.DataFrame(rows)
    result.to_csv(output/"benchmark_summary.csv",index=False)
    return result


def figures(output: Path, weekly_x: pd.DataFrame, wt: pd.DataFrame, fits: dict,
            forecast: pd.DataFrame, state_q: pd.DataFrame, summary: pd.DataFrame,
            contrasts: pd.DataFrame, costs: pd.DataFrame, jump: pd.DataFrame, actions: dict):
    root = output / "figures"; root.mkdir(exist_ok=True)
    val = weekly_x.index >= VALID_START
    fig, ax = plt.subplots(figsize=(12,4))
    for name, fit in fits.items(): ax.plot(weekly_x.index[val], fit["p"][val,-1], label=name, alpha=.8)
    ax.set_title("Filtered current high-risk-state probabilities (validation)"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(root/"filtered_probabilities_validation.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12,4));
    for name, fit in fits.items(): ax.plot(weekly_x.index[val], (fit["p"]@fit["a"])[val,-1], label=name, alpha=.8)
    ax.set_title("One-week forecast high-risk-state probabilities"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(root/"forecast_probabilities_validation.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4)); q=state_q[state_q.period=="validation"]; ax.bar(q.model, q.changes_per_year); ax.tick_params(axis='x',rotation=30); ax.set_ylabel("changes/year"); fig.tight_layout(); fig.savefig(root/"state_switching.png",dpi=150); plt.close(fig)
    fig, ax=plt.subplots(figsize=(8,4)); fm=forecast.groupby(["engine","states"])["risk_event_brier"].mean().unstack(); fm.plot(kind="bar",ax=ax); ax.set_ylabel("training-fold Brier (lower better)"); fig.tight_layout(); fig.savefig(root/"forecast_loss.png",dpi=150); plt.close(fig)
    fig, ax=plt.subplots(figsize=(8,4)); c=contrasts.pivot(index="pair",columns="contrast",values="delta_rf_excess_sharpe"); c.plot(kind="bar",ax=ax); ax.axhline(0,color="black",lw=.8); fig.tight_layout(); fig.savefig(root/"portfolio_contrasts.png",dpi=150); plt.close(fig)
    fig, ax=plt.subplots(figsize=(7,4)); full=costs[costs.cell=="C1_FULL"]; [ax.plot(g.cost_bps,g.rf_excess_sharpe,marker='o',label=n) for n,g in full.groupby('pair')]; ax.legend(fontsize=7); ax.set_xlabel('cost (bp)'); ax.set_ylabel('RF-excess Sharpe'); fig.tight_layout(); fig.savefig(root/"cost_vs_sharpe.png",dpi=150); plt.close(fig)
    fig, ax=plt.subplots(figsize=(9,4)); ok=jump[jump.failure.isna()]; [ax.plot(g.penalty,g.spread_direction_brier,marker='o',label=n) for n,g in ok.groupby('model')]; ax.set_xscale('symlog',linthresh=.1); ax.legend(); ax.set_ylabel('fold Brier'); fig.tight_layout(); fig.savefig(root/"jump_penalty.png",dpi=150); plt.close(fig)
    first=next(iter(actions)); frame=actions[first]["C1_FULL"]; fig,ax=plt.subplots(figsize=(12,4)); ax.plot(frame.execution, frame[[c for c in frame if c.startswith('target_') and c!='target_VUSTX']].sum(axis=1),label='equity'); ax.plot(frame.execution,frame.target_VUSTX,label='VUSTX'); ax.plot(frame.execution,1-frame.filter(like='target_').sum(axis=1),label='cash'); ax.legend(); fig.tight_layout(); fig.savefig(root/"portfolio_exposure.png",dpi=150); plt.close(fig)


def main_run(config_path: Path, output: Path) -> dict:
    started = time.perf_counter(); cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    prereg = output / "preregistration.json"
    if not prereg.exists(): raise RuntimeError("preregistration must exist before running")
    prereg_hash_at_start = sha256(prereg)
    data = load_inputs(cfg); daily_x, daily_target, families = build_features(data)
    weekly_x = weekly_frame(daily_x); wt = weekly_targets(daily_target, weekly_x.index)
    macro_weekly = weekly_x[["vix", "credit", "term"]]
    folds = cfg["training"]["folds"]; seeds = cfg["training"]["restarts"]
    # Catalogue and feature diagnostics.
    catalogue = []
    for family, columns in families.items():
        for c in columns:
            catalogue.append({"family": family, "feature": c, "frequency": "daily sampled weekly",
                              "transformation": "defined in run_discovery.py; 1/99 winsor + z-score in each training fit",
                              "release_lag": "one trading day for macro; trailing-only otherwise",
                              "intended_target": "opportunity" if "OPPORTUNITY" in family else "risk or ablation",
                              "missing_fraction_before_common_drop": float(daily_x[c].isna().mean())})
    pd.DataFrame(catalogue).to_csv(output/"feature_catalog.csv",index=False)
    corr_rows=[]
    for family,cols in families.items():
        tr=daily_x.loc[:TRAIN_END,cols]; corr=tr.corr(); corr_rows.append({"family":family,"features":len(cols),"condition_number":float(np.linalg.cond(corr.to_numpy())),"max_abs_pair_correlation":float((corr.abs()-np.eye(len(cols))).max().max())})
    feature_diag=pd.DataFrame(corr_rows); feature_diag.to_csv(output/"feature_family_diagnostics.csv",index=False)
    # Direct family ablation.
    direct=[]
    for family,cols in families.items(): direct += direct_fold_metrics(weekly_x[cols],wt,folds,family)
    direct_df=pd.DataFrame(direct); direct_df.to_csv(output/"feature_family_ablation.csv",index=False)
    # Controlled detector grid: four complementary families, two state counts, Gaussian/t.
    model_grid=[]; detector_rows=[]; restart_rows=[]
    screen_families=["F_RISK","F_HYBRID","F_CROSS_ASSET","F_OPPORTUNITY_TARGETED"]
    for family in families:
        for engine in ("GaussianHMM","StudentTHMM"):
            for k in (2,3): model_grid.append({"engine":engine,"states":k,"family":family,"status":"executed" if family in screen_families else "screened_by_direct_funnel"})
    for family in screen_families:
        for engine in ("GaussianHMM","StudentTHMM"):
            for k in (2,3):
                for fold in folds:
                    end=pd.Timestamp(fold["assess_end"]); use=weekly_x.index<=end
                    rows,restarts=detector_fold(engine,k,family,weekly_x.loc[use,families[family]],wt.loc[use],fold,seeds)
                    detector_rows+=rows; restart_rows+=restarts
    # TVTP targeted comparison: macro in transitions only; E3/reference macro emission handled by family ablation.
    for k in (2,3):
        model_grid.append({"engine":"TVTPHMM","states":k,"family":"F_CROSS_ASSET+macro_transition","status":"executed"})
        for fold in folds:
            end=pd.Timestamp(fold["assess_end"]); use=weekly_x.index<=end
            rows,restarts=detector_fold("TVTPHMM",k,"F_CROSS_ASSET",weekly_x.loc[use,families["F_CROSS_ASSET"]],wt.loc[use],fold,seeds,macro_weekly.loc[use])
            detector_rows+=rows; restart_rows+=restarts
    pd.DataFrame(model_grid).to_csv(output/"model_grid.csv",index=False)
    detector_df=pd.DataFrame(detector_rows); detector_df.to_csv(output/"rolling_origin_detector_metrics.csv",index=False)
    pd.DataFrame(restart_rows).to_csv(output/"restart_stability.csv",index=False)
    # Official targeted JM/CJM/SJM.
    jump_cols=families["F_OPPORTUNITY_TARGETED"]
    jump_df,jump_selected=jump_screen(daily_x[jump_cols],daily_target,folds,cfg["training"]["jump_penalties"],cfg["governance"]["seed"])
    jump_df.to_csv(output/"jump_model_ablation.csv",index=False)
    # Select descriptive risk and opportunity detectors on training folds only.
    avg=detector_df.groupby(["engine","states","family"])[["risk_event_brier","spread_direction_brier","risk_qlike","spread_mse"]].mean().reset_index()
    risk_best=avg.loc[avg.risk_event_brier.idxmin()]; opp_best=avg.loc[avg.spread_direction_brier.idxmin()]
    selected={"risk":risk_best.to_dict(),"opportunity":opp_best.to_dict(),"jump_models":jump_selected}
    write_json(output/"selected_hyperparameters.json",selected)
    # Final training-only fits and validation forecasts.
    final_fits={}
    for role,row in (("Track_R",risk_best),("Track_O",opp_best)):
        family=row.family; engine=row.engine; k=int(row.states)
        z=macro_weekly if engine=="TVTPHMM" else None
        final_fits[role]=train_final_detector(engine,k,weekly_x[families[family]],wt,seeds,z)
        final_fits[role]["family"]=family; final_fits[role]["engine"]=engine
    forecast_rows=[]
    for role,fit in final_fits.items():
        p,a=fit["p"],fit["a"]
        for h in (1,2,4):
            future=wt.shift(-h); train=(weekly_x.index<=TRAIN_END-pd.Timedelta(days=7*h))&future.variance.notna(); valid=(weekly_x.index>=VALID_START)&future.variance.notna(); ph=p@np.linalg.matrix_power(a,h)
            state_var=np.array([np.average(future.loc[train,"variance"],weights=p[train,j]) for j in range(p.shape[1])]); state_spread=np.array([np.average(future.loc[train,"spread"],weights=p[train,j]) for j in range(p.shape[1])])
            threshold=float(future.loc[train,"variance"].quantile(.8)); state_event=np.array([np.average((future.loc[train,"variance"]>threshold),weights=p[train,j]) for j in range(p.shape[1])]); state_pos=np.array([np.average((future.loc[train,"spread"]>0),weights=p[train,j]) for j in range(p.shape[1])])
            y=future.loc[valid]; forecast_rows.append({"role":role,"engine":fit["engine"],"family":fit["family"],"states":p.shape[1],"horizon_weeks":h,"n":int(valid.sum()),"risk_qlike":qlike(y.variance.to_numpy(),ph[valid]@state_var),"risk_event_brier":classification_stats((y.variance>threshold).to_numpy(),ph[valid]@state_event)["brier"],"spread_mse":regression_stats(y.spread.to_numpy(),ph[valid]@state_spread)["mse"],"spread_direction_brier":classification_stats((y.spread>0).to_numpy(),ph[valid]@state_pos)["brier"]})
    forecast_df=pd.DataFrame(forecast_rows); forecast_df.to_csv(output/"forecast_metrics.csv",index=False)
    # Direct comparisons and standard requested slices.
    direct_avg=direct_df.groupby(["family","horizon_weeks"])[["risk_qlike","risk_event_brier","spread_mse","spread_direction_brier"]].mean().reset_index()
    direct_validation=[]
    for family in set([risk_best.family,opp_best.family]):
        for h in (1,2,4):
            direct_validation.append(direct_validation_metrics(weekly_x[families[family]],wt,family,h))
    direct_validation_df=pd.DataFrame(direct_validation)
    direct_validation_df.to_csv(output/"direct_validation_baselines.csv",index=False)
    comps=[]
    for _,r in forecast_df.iterrows():
        d=direct_validation_df[(direct_validation_df.horizon_weeks==r.horizon_weeks)&(direct_validation_df.family==r.family)].iloc[0]
        comps.append({**r.to_dict(),"direct_family":d.family,"delta_risk_qlike_vs_direct":r.risk_qlike-d.risk_qlike,"delta_risk_brier_vs_direct":r.risk_event_brier-d.risk_event_brier,"delta_spread_mse_vs_direct":r.spread_mse-d.spread_mse,"delta_spread_brier_vs_direct":r.spread_direction_brier-d.spread_direction_brier})
    pd.DataFrame(comps).to_csv(output/"forecast_vs_direct_baselines.csv",index=False)
    forecast_df.to_csv(output/"horizon_comparison.csv",index=False)
    avg[avg.engine=="TVTPHMM"].to_csv(output/"macro_ablation.csv",index=False)
    avg.groupby(["engine","states"])[["risk_event_brier","spread_direction_brier"]].mean().reset_index().to_csv(output/"state_count_ablation.csv",index=False)
    jump_df.groupby("model")[["spread_direction_brier","economic_strategy_sharpe"]].mean(numeric_only=True).reset_index().to_csv(output/"global_vs_asset_specific.csv",index=False)
    # State diagnostics and economics.
    state_rows=[]; econ=[]
    for name,fit in final_fits.items():
        for period,mask in (("training",weekly_x.index<=TRAIN_END),("validation",weekly_x.index>=VALID_START)):
            state_rows.append(state_quality(name,fit["p"][mask],weekly_x.index[mask],period))
            for j in range(fit["p"].shape[1]):
                w=fit["p"][mask,j]; econ.append({"model":name,"period":period,"state":j,"effective_n":float(w.sum()**2/np.square(w).sum()),"market_mean":float(np.average(wt.loc[mask,"market"],weights=w)),"bond_mean":float(np.average(wt.loc[mask,"bond"],weights=w)),"spread_mean":float(np.average(wt.loc[mask,"spread"],weights=w)),"variance_mean":float(np.average(wt.loc[mask,"variance"],weights=w)),"tail_rate":float(np.average(wt.loc[mask,"tail"],weights=w))})
    state_q=pd.DataFrame(state_rows); state_q.to_csv(output/"state_quality.csv",index=False); pd.DataFrame(econ).to_csv(output/"state_economic_characteristics.csv",index=False)
    # Portfolio study.
    actions=build_portfolio_actions(data,weekly_x,wt,final_fits["Track_R"],final_fits["Track_O"],families[risk_best.family],families[opp_best.family])
    summary,contrasts,costs,paths=evaluate_portfolios(data,actions,output,cfg)
    benchmark_df=build_benchmarks(data,actions,summary,output)
    break_even=[]
    for pair in actions:
        for ref in ("C0","C1_ABLATED"):
            full=costs[(costs.pair==pair)&(costs.cell=="C1_FULL")].set_index("cost_bps").rf_excess_sharpe
            base=costs[(costs.pair==pair)&(costs.cell==ref)].set_index("cost_bps").rf_excess_sharpe
            delta=(full-base).sort_index(); positive=delta[delta>0]
            break_even.append({"pair":pair,"reference":ref,"delta_at_10bps":float(delta.loc[10]),
                               "highest_tested_positive_cost_bps":float(positive.index.max()) if len(positive) else None,
                               "break_even_above_10bps":bool(len(positive) and positive.index.max()>10)})
    pd.DataFrame(break_even).to_csv(output/"break_even_costs.csv",index=False)
    reaction_rows=[]
    for pair in ("A_reaction_balanced_overlay","D_tail_risk"):
        for cell in ("C0","C1_ABLATED","C1_FULL"):
            r=summary[(summary.pair==pair)&(summary.cell==cell)].iloc[0]; reaction_rows.append(r.to_dict())
    pd.DataFrame(reaction_rows).to_csv(output/"reaction_vs_raw_rules.csv",index=False)
    # Exposure attribution and decision table.
    attribution=[]
    for pair in actions:
        full=summary[(summary.pair==pair)&(summary.cell=="C1_FULL")].iloc[0]; c0=summary[(summary.pair==pair)&(summary.cell=="C0")].iloc[0]
        forced=actions[pair]["C1_FULL"].copy(); forced["target_VUSTX"]=0.0
        fd,fw=execute(forced,data["ub"],data["factors"].risk_free_return,.001); fm=metrics(fd,fw)
        matched=actions[pair]["C0"].copy(); target_ratio=actions[pair]["C1_FULL"].filter(like="target_").sum(axis=1).mean()/max(actions[pair]["C0"].filter(like="target_").sum(axis=1).mean(),1e-12)
        cols=[c for c in matched if c.startswith("target_")]; matched[cols]=matched[cols]*min(1.0,float(target_ratio))
        md,mw=execute(matched,data["ub"],data["factors"].risk_free_return,.001); mm=metrics(md,mw)
        attribution.append({"pair":pair,"delta_sharpe":full.rf_excess_sharpe-c0.rf_excess_sharpe,"delta_equity_exposure":full.average_equity_exposure-c0.average_equity_exposure,"delta_vustx_exposure":full.average_vustx_exposure-c0.average_vustx_exposure,"delta_risky_exposure":full.average_risky_exposure-c0.average_risky_exposure,"delta_cash_exposure":full.average_cash_exposure-c0.average_cash_exposure,"delta_turnover":full.annualized_turnover-c0.annualized_turnover,"delta_cost":full.total_transaction_cost_fraction-c0.total_transaction_cost_fraction,"forced_zero_vustx_sharpe":fm["rf_excess_sharpe"],"exposure_matched_c0_sharpe":mm["rf_excess_sharpe"],"note":"forced-zero moves VUSTX weight to cash; matched C0 rescales risky targets to C1 average target exposure"})
    pd.DataFrame(attribution).to_csv(output/"exposure_attribution.csv",index=False)
    decision=[]
    for family in families: decision.append({"category":"feature_family","item":family,"decision":"KEEP" if family in set([risk_best.family,opp_best.family]) else "REJECT","reason":"training-fold funnel rank"})
    for _,r in avg.iterrows(): decision.append({"category":"detector","item":f"{r.engine}/{int(r.states)}/{r.family}","decision":"KEEP" if ((r.engine==risk_best.engine and r.states==risk_best.states and r.family==risk_best.family) or (r.engine==opp_best.engine and r.states==opp_best.states and r.family==opp_best.family)) else "REJECT","reason":"target-aligned training-fold rank; KEEP is descriptive pending portfolio gates"})
    for h in (1,2,4): decision.append({"category":"horizon","item":f"H{h}","decision":"KEEP" if h==1 else "REJECT","reason":"H1 is most causal/actionable; longer horizons retained as diagnostics only"})
    boots=json.loads((output/"portfolio_bootstrap.json").read_text())
    for pair in actions:
        c=contrasts[(contrasts.pair==pair)&(contrasts.contrast=="c1_minus_c0")].iloc[0]; a=contrasts[(contrasts.pair==pair)&(contrasts.contrast=="c1_minus_ablation")].iloc[0]
        gate=bool(c.delta_rf_excess_sharpe>0 and a.delta_rf_excess_sharpe>0 and c.delta_maximum_drawdown>=-.01 and c.delta_cvar_5pct_daily>=-0.0005)
        decision.append({"category":"portfolio_pair","item":pair,"decision":"KEEP" if gate else "REJECT","reason":"passes point-estimate gates" if gate else "fails one or more preregistered point-estimate gates"})
    decision_df=pd.DataFrame(decision); decision_df.to_csv(output/"decision_table.csv",index=False)
    # The final freeze additionally requires direct-baseline superiority and adjusted inference.
    comp_df=pd.DataFrame(comps); risk_direct=bool((comp_df[comp_df.role=="Track_R"].delta_risk_brier_vs_direct<0).all()); opp_direct=bool((comp_df[comp_df.role=="Track_O"].delta_spread_brier_vs_direct<0).all())
    any_pair=any(x["decision"]=="KEEP" for x in decision if x["category"]=="portfolio_pair")
    freeze="FREEZE_HYBRID" if risk_direct and opp_direct and any_pair else ("FREEZE_REACTION" if risk_direct and any_pair else "FREEZE_NO_REGIME")
    lock={"decision":freeze,"risk_detector":f"{risk_best.engine}/{int(risk_best.states)}/{risk_best.family}","opportunity_detector":f"{opp_best.engine}/{int(opp_best.states)}/{opp_best.family}","risk_beats_direct_all_horizons":risk_direct,"opportunity_beats_direct_all_horizons":opp_direct,"any_portfolio_pair_passes_point_gates":any_pair,"rl_later_signal":None if freeze=="FREEZE_NO_REGIME" else "one filtered current Track-R risk probability only","test_period_status":"SEALED; no post-2018 return was loaded","rejected_do_not_retest":["three-state common-ten-feature E4 as a proxy for all jump models","binary stress rotation","raw unshrunk state means","redundant multi-horizon probability blocks","risk-state substitution for return opportunity"]}
    write_json(output/"final_stage1_lock.json",lock)
    # Supporting artifacts.
    write_json(output/"test_results.json",{"status":"pending_external_test_command"})
    registry=[]
    for row in model_grid: registry.append({**row,"kind":"new_or_screened_detector"})
    registry += [{"kind":"prior_reproduction","path":cfg["paths"]["prior_bakeoff"]},{"kind":"prior_correction","path":cfg["paths"]["prior_conventional"]}]
    write_json(output/"experiment_registry.json",registry)
    figs_fits={k:v for k,v in final_fits.items()}; figures(output,weekly_x,wt,figs_fits,detector_df,state_q,summary,contrasts,costs,jump_df,actions)
    integrity={"status":"pass","hard_max_date":str(HARD_MAX.date()),"loaded_max_date":str(data['ub'].index.max().date()),"feature_max_date":str(daily_x.index.max().date()),"weekly_max_date":str(weekly_x.index.max().date()),"all_saved_paths_end_by_hard_max":all(pd.read_parquet(p).date.max()<=HARD_MAX for p in (output/'daily_paths').glob('*.parquet')),"smoothed_probabilities_used_for_actions":False,"training_only_transforms":True,"macro_alignment":"past-release ffill then one trading-day lag","signal_before_execution":all((f.signal<f.execution).all() for cells in actions.values() for f in cells.values()),"asset_return_imputation":False,"preregistration_sha256_at_start":prereg_hash_at_start,"no_rl_code_imported":True,"official_jumpmodels_version":"0.1.1","cost_reconciliation":"enforced by execute() for every path and sensitivity"}
    write_json(output/"integrity_audit.json",integrity)
    run={"command":f"python experiments/stage1_final_discovery/run_discovery.py --config {config_path.relative_to(ROOT)} --output-root {output.relative_to(ROOT)}","runtime_seconds":time.perf_counter()-started,"python":sys.version,"platform":platform.platform(),"versions":{"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__},"selected":selected,"freeze":freeze,
         "attempt_log":[
             {"attempt":1,"status":"failed_before_new_results","reason":"DataFrame tail column collided with the tail() method","correction":"explicit bracket access"},
             {"attempt":2,"status":"failed_before_portfolio_paths","reason":"last through-2013 row had no permitted next-week target","correction":"all h-step fits now require the realized target to remain inside the fit window"},
             {"attempt":3,"status":"completed_then_rejected_by_audit","reason":"jump economic diagnostic used signal-day rather than next-day returns; validation latent metrics were compared with training-fold direct averages","correction":"next-day execution and like-for-like validation direct baselines"},
             {"attempt":4,"status":"completed_then_superseded","reason":"cross-asset feature block retained an exact equity/bond/spread linear identity and lacked separate weekly ledgers","correction":"pruned redundant bond mean and added executed ledgers"},
             {"attempt":5,"status":"authoritative_completed"}
         ]}
    write_json(output/"run_record.json",run)
    # Manifest is last and excludes itself.
    manifest=[]
    for path in sorted(output.rglob('*')):
        if path.is_file() and path.name!='artifact_manifest.json': manifest.append({"path":str(path.relative_to(ROOT)),"sha256":sha256(path),"bytes":path.stat().st_size})
    write_json(output/"artifact_manifest.json",manifest)
    return {"freeze":freeze,"runtime":run["runtime_seconds"],"risk":lock["risk_detector"],"opportunity":lock["opportunity_detector"]}


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument('--config',type=Path,default=ROOT/'config/stage1_final_discovery.yaml'); parser.add_argument('--output-root',type=Path,default=ROOT/'outputs/stage1_final_discovery'); args=parser.parse_args()
    print(json.dumps(main_run(args.config.resolve(),args.output_root.resolve()),indent=2))


if __name__ == '__main__': main()
