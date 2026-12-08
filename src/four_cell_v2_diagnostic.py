"""Isolated, development-only methodology diagnostics for four_cell_v2.

Every public data operation fails closed beyond 2018-12-31.  This module never
loads the EW panel and never calls the unpartitioned v2 loaders.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.special import logsumexp
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.linear_model import LogisticRegression

from .four_cell_v2_data import load_factors, load_panel, sha256_file
from .regime_engines import TVTPGaussianHMM, gauss_logB


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "four_cell_v2_diagnostic.yaml"
HARD_MAX_DATE = pd.Timestamp("2018-12-31")
INDUSTRIES = ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq",
              "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]
EMISSION_COLUMNS = ["log_rv_short", "log_rv_medium", "rv_ratio",
                    "downside_share", "avg_corr_63", "pc1_share_63"]
MACRO_COLUMNS = ["log_vix_lag1", "baa10y_lag1", "t10y2y_lag1"]


def load_diagnostic_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg.get("schema") != "four_cell_v2_diagnostic/v1":
        raise ValueError("unexpected diagnostic schema")
    if cfg["governance"]["selection_panel"] != "vw":
        raise ValueError("candidate selection must use the primary VW panel")
    if cfg["governance"]["permit_test_or_confirmatory_returns"]:
        raise ValueError("diagnostic configuration may not enable later returns")
    return cfg


def assert_development_dates(obj: pd.DataFrame | pd.Series | pd.DatetimeIndex, context="diagnostic"):
    idx = obj if isinstance(obj, pd.DatetimeIndex) else pd.DatetimeIndex(obj.index)
    if len(idx) and idx.max() > HARD_MAX_DATE:
        raise ValueError(f"{context} contains prohibited date {idx.max().date()}")
    return True


def load_development_data() -> dict[str, pd.DataFrame]:
    """Load only named train/validation partitions; never open later return rows."""
    parts: dict[str, pd.DataFrame] = {}
    for partition in ("train", "validation"):
        vw = load_panel("vw", "simple", partition=partition)
        factors = load_factors(partition=partition)
        assert list(vw.columns) == INDUSTRIES
        assert_development_dates(vw, f"VW {partition}")
        assert_development_dates(factors, f"factors {partition}")
        parts[f"vw_{partition}"] = vw
        parts[f"factors_{partition}"] = factors
    return parts


@dataclass(frozen=True)
class TrainTransform:
    lower: pd.Series
    upper: pd.Series
    mean: pd.Series
    scale: pd.Series

    def apply(self, frame: pd.DataFrame) -> pd.DataFrame:
        assert_development_dates(frame, "transformation input")
        clipped = frame.clip(self.lower, self.upper, axis="columns")
        return (clipped - self.mean) / self.scale


def fit_train_transform(frame: pd.DataFrame, q=(0.01, 0.99)) -> TrainTransform:
    assert_development_dates(frame, "training transform fit")
    if frame.index.max() > pd.Timestamp("2013-12-31"):
        raise ValueError("scaler/winsorizer must be fitted on training only")
    lower, upper = frame.quantile(q[0]), frame.quantile(q[1])
    clipped = frame.clip(lower, upper, axis="columns")
    scale = clipped.std(ddof=0).replace(0.0, 1.0)
    return TrainTransform(lower, upper, clipped.mean(), scale)


def load_causal_macro(market_dates: pd.DatetimeIndex,
                      config_path: str | Path = DEFAULT_CONFIG) -> tuple[pd.DataFrame, dict[str, Any]]:
    """As-of align official observations, then lag one market trading day.

    Forward filling carries the last *past* release across non-release days; shift(1)
    ensures even same-date closes cannot enter that date's decision.  No backfill.
    """
    assert_development_dates(market_dates, "macro alignment calendar")
    cfg = load_diagnostic_config(config_path)
    root = ROOT / cfg["paths"]["macro_raw"]
    aligned, metadata = {}, {"series": {}, "rule": "past-only ffill then one-market-day shift"}
    for sid, spec in cfg["macro"]["sources"].items():
        path = root / spec["file"]
        observed_hash = sha256_file(path)
        if observed_hash != spec["sha256"]:
            raise ValueError(f"macro checksum mismatch: {sid}")
        raw = pd.read_csv(path, parse_dates=["observation_date"]).set_index("observation_date")
        values = pd.to_numeric(raw[sid], errors="coerce").sort_index()
        available = values.reindex(market_dates).ffill().shift(1)
        aligned[sid] = available
        metadata["series"][sid] = {
            "url": spec["official_url"], "units": spec["units"], "sha256": observed_hash,
            "raw_first": str(values.index.min().date()), "raw_last": str(values.index.max().date()),
            "raw_missing": int(values.isna().sum()), "aligned_missing": int(available.isna().sum()),
        }
    out = pd.DataFrame(aligned, index=market_dates)
    out = out.rename(columns={"VIXCLS": "vix", "BAA10Y": "baa10y_lag1", "T10Y2Y": "t10y2y_lag1"})
    out["log_vix_lag1"] = np.log(out.pop("vix"))
    out = out[MACRO_COLUMNS]
    assert not out.iloc[1:].isna().any().any(), "unexpected macro gap after causal alignment"
    return out, metadata


def _dependence_features(industries: pd.DataFrame, window=63) -> pd.DataFrame:
    arr = industries.to_numpy(float)
    avg_corr = np.full(len(arr), np.nan); pc1 = np.full(len(arr), np.nan)
    for i in range(window - 1, len(arr)):
        x = arr[i-window+1:i+1]
        cov = np.cov(x, rowvar=False, ddof=1)
        sd = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
        corr = cov / np.outer(sd, sd)
        avg_corr[i] = corr[np.triu_indices_from(corr, 1)].mean()
        eig = np.linalg.eigvalsh(cov)
        pc1[i] = eig[-1] / max(eig.sum(), 1e-18)
    return pd.DataFrame({"avg_corr_63": avg_corr, "pc1_share_63": pc1}, index=industries.index)


def build_stage1_features(underlying: pd.Series, industries: pd.DataFrame,
                          frequency: str) -> tuple[pd.DataFrame, pd.Series]:
    assert frequency in ("daily", "weekly")
    assert underlying.index.equals(industries.index)
    assert_development_dates(underlying, "Stage-1 feature input")
    r2, neg2 = underlying.pow(2), underlying.where(underlying < 0, 0.0).pow(2)
    dep = _dependence_features(industries)
    if frequency == "daily":
        rv_s, rv_m = r2.rolling(5).sum(), r2.rolling(21).sum()
        features = pd.DataFrame(index=underlying.index)
        features["log_rv_short"] = np.log(rv_s.clip(lower=1e-12))
        features["log_rv_medium"] = np.log(rv_m.clip(lower=1e-12))
        features["rv_ratio"] = (rv_s / 5.0) / (rv_m / 21.0).clip(lower=1e-12)
        features["downside_share"] = neg2.rolling(21).sum() / rv_m.clip(lower=1e-12)
        features = features.join(dep)
        target_rv = rv_m / 21.0
    else:
        iso = underlying.index.isocalendar()
        gid = pd.Series(list(zip(iso.year, iso.week)), index=underlying.index)
        rows = []
        for _, loc in gid.groupby(gid, sort=False).groups.items():
            ix = pd.DatetimeIndex(loc); rr = underlying.loc[ix]
            rows.append((ix[-1], float((rr**2).sum()), float((rr.where(rr < 0, 0.0)**2).sum()), len(rr)))
        week = pd.DataFrame(rows, columns=["date", "rv", "down", "n"]).set_index("date")
        med_rv, med_n = week["rv"].rolling(4).sum(), week["n"].rolling(4).sum()
        features = pd.DataFrame(index=week.index)
        features["log_rv_short"] = np.log(week["rv"].clip(lower=1e-12))
        features["log_rv_medium"] = np.log(med_rv.clip(lower=1e-12))
        features["rv_ratio"] = (week["rv"] / week["n"]) / (med_rv / med_n).clip(lower=1e-12)
        features["downside_share"] = week["down"].rolling(4).sum() / med_rv.clip(lower=1e-12)
        features = features.join(dep.loc[week.index])
        target_rv = med_rv / med_n
    features = features[EMISSION_COLUMNS].replace([np.inf, -np.inf], np.nan)
    valid = features.notna().all(axis=1) & target_rv.notna()
    return features.loc[valid], target_rv.loc[valid]


def transition_matrix(model: TVTPGaussianHMM, z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, float)
    logits = model.b0 + np.einsum("ikp,p->ik", model.b, z)
    logits -= logits.max(axis=1, keepdims=True)
    a = np.exp(logits); a /= a.sum(axis=1, keepdims=True)
    return a


def predictive_term_structure(model: TVTPGaussianHMM, filtered: np.ndarray,
                              latest_z: np.ndarray, horizons: tuple[int, int]) -> np.ndarray:
    """Hold latest causally available z fixed throughout each forecast recursion."""
    a = transition_matrix(model, latest_z)
    out = [np.asarray(filtered, float)]
    for horizon in horizons:
        out.append(np.asarray(filtered, float) @ np.linalg.matrix_power(a, int(horizon)))
    result = np.stack(out)
    if not np.allclose(result.sum(axis=1), 1.0, atol=1e-10):
        raise AssertionError("predictive probabilities do not normalize")
    return result


def _mixture_log_density(x: np.ndarray, probabilities: np.ndarray,
                         mu: np.ndarray, var: np.ndarray) -> float:
    logb = gauss_logB(np.asarray(x)[None], mu, var)[0]
    return float(logsumexp(np.log(np.clip(probabilities, 1e-15, 1.0)) + logb))


def fit_stage1_candidate(underlying: pd.Series, industries: pd.DataFrame,
                         macro: pd.DataFrame, frequency: str, cfg: dict[str, Any]) -> dict[str, Any]:
    features, realized_var = build_stage1_features(underlying, industries, frequency)
    macro_f = macro.reindex(features.index, method="ffill")
    valid = macro_f.notna().all(axis=1)
    features, realized_var, macro_f = features.loc[valid], realized_var.loc[valid], macro_f.loc[valid]
    is_train = features.index <= pd.Timestamp(cfg["governance"]["train_end"])
    if not is_train.any() or is_train.all(): raise ValueError("candidate requires train and validation")
    x_transform = fit_train_transform(features.loc[is_train])
    z_transform = fit_train_transform(macro_f.loc[is_train])
    X, Z = x_transform.apply(features).to_numpy(), z_transform.apply(macro_f).to_numpy()
    best, restarts = None, []
    for seed in cfg["stage1"]["restarts"]:
        try:
            model = TVTPGaussianHMM(3, n_iter=cfg["stage1"]["max_em_iterations"],
                                    random_state=seed, beta_l2=cfg["stage1"]["beta_l2"])
            model.fit(X[is_train], Z[is_train])
            rec = {"seed": seed, "training_loglik": float(model.loglik_), "failure": None}
            if np.isfinite(model.loglik_) and (best is None or model.loglik_ > best[0]): best = (model.loglik_, model)
        except Exception as exc:
            rec = {"seed": seed, "training_loglik": None, "failure": f"{type(exc).__name__}: {exc}"}
        restarts.append(rec)
    if best is None: raise RuntimeError(f"all TVTP restarts failed: {restarts}")
    model = best[1]
    filtered = model.filtered(X, Z)
    # Label by training responsibility-weighted observable realized variance.
    state_rv = np.array([(filtered[is_train, k] * realized_var.loc[is_train]).sum() /
                         filtered[is_train, k].sum() for k in range(3)])
    order = np.argsort(state_rv)
    filtered_ordered = filtered[:, order]
    horizons = tuple(cfg["stage1"]["horizons"][frequency])
    terms = np.stack([predictive_term_structure(model, filtered[i], Z[i], horizons)[:, order]
                      for i in range(len(features))])
    threshold = float(realized_var.loc[is_train].quantile(cfg["stage1"]["high_vol_training_quantile"]))
    # Training-only soft state event rates and future-RV conditional means.
    h_metrics = {}
    for h_index, h in enumerate(horizons, start=1):
        future_rv = realized_var.shift(-h)
        future_x = pd.DataFrame(X, index=features.index).shift(-h)
        train_valid = is_train & future_rv.notna() & (future_rv.index.to_series().shift(-h) <= pd.Timestamp(cfg["governance"]["train_end"]))
        # The last condition above can become NaN; explicit positional train boundary is safer.
        train_valid = np.asarray(is_train) & np.isfinite(future_rv.to_numpy())
        train_valid[np.flatnonzero(is_train)[-max(h, 1):]] = False
        event = (future_rv > threshold).astype(float).to_numpy()
        q_state = np.array([(filtered_ordered[train_valid, k] * event[train_valid]).sum() /
                            filtered_ordered[train_valid, k].sum() for k in range(3)])
        m_state = np.array([(filtered_ordered[train_valid, k] * future_rv.to_numpy()[train_valid]).sum() /
                            filtered_ordered[train_valid, k].sum() for k in range(3)])
        pred_event = terms[:, h_index] @ q_state
        pred_rv = terms[:, h_index] @ m_state
        val = (~np.asarray(is_train)) & np.isfinite(future_rv.to_numpy())
        y, pv, rv_y, rv_p = event[val], np.clip(pred_event[val], 1e-8, 1-1e-8), future_rv.to_numpy()[val], pred_rv[val]
        unconditional=float(event[train_valid].mean())
        persistence_event=(realized_var.to_numpy()[val] > threshold).astype(float)
        # Fixed L2 probe; regularization is prespecified, trained only before 2014.
        probe_base=LogisticRegression(C=1.0,solver="lbfgs",max_iter=1000,random_state=0)
        probe_regime=LogisticRegression(C=1.0,solver="lbfgs",max_iter=1000,random_state=0)
        probe_base.fit(X[train_valid],event[train_valid]); probe_regime.fit(np.c_[X[train_valid],terms[train_valid].reshape(train_valid.sum(),9)],event[train_valid])
        probe_base_p=probe_base.predict_proba(X[val])[:,1]
        probe_regime_p=probe_regime.predict_proba(np.c_[X[val],terms[val].reshape(val.sum(),9)])[:,1]
        # Descriptive validation calibration regression; never used to transform forecasts.
        logits=np.log(pv/(1-pv)); design=np.c_[np.ones(len(logits)),logits]
        cal=minimize(lambda b: float(np.sum(np.logaddexp(0,design@b)-y*(design@b))),np.array([0.,1.]),method="BFGS")
        density = [_mixture_log_density(future_x.to_numpy()[i], terms[i, h_index],
                                       model.mu[order], model.var[order]) for i in np.flatnonzero(val)]
        h_metrics[f"h{h_index}"] = {
            "steps": int(h), "n": int(val.sum()), "predictive_log_density_mean": float(np.mean(density)),
            "brier": float(brier_score_loss(y, pv)), "log_loss": float(log_loss(y, pv, labels=[0, 1])),
            "auc": float(roc_auc_score(y, pv)) if len(np.unique(y)) == 2 else None,
            "mse_future_variance": float(np.mean((rv_y-rv_p)**2)),
            "qlike": float(np.mean(rv_y/np.clip(rv_p, 1e-12, None) + np.log(np.clip(rv_p, 1e-12, None)))),
            "calibration_intercept": float(cal.x[0]), "calibration_slope": float(cal.x[1]),
            "unconditional_brier": float(brier_score_loss(y, np.full_like(y, unconditional))),
            "unconditional_log_loss": float(log_loss(y,np.full_like(y,unconditional),labels=[0,1])),
            "persistence_brier": float(brier_score_loss(y,persistence_event)),
            "persistence_mse": float(np.mean((rv_y-realized_var.to_numpy()[val])**2)),
            "simple_realized_variance_qlike": float(np.mean(rv_y/np.clip(realized_var.to_numpy()[val],1e-12,None)+np.log(np.clip(realized_var.to_numpy()[val],1e-12,None)))),
            "probe_base_brier": float(brier_score_loss(y,probe_base_p)),
            "probe_base_plus_regime_brier": float(brier_score_loss(y,probe_regime_p)),
            "probe_base_log_loss": float(log_loss(y,probe_base_p,labels=[0,1])),
            "probe_base_plus_regime_log_loss": float(log_loss(y,probe_regime_p,labels=[0,1])),
        }
    states = np.argmax(filtered_ordered, axis=1)
    def state_summary(mask):
        s = states[mask]; counts = np.bincount(s, minlength=3)
        transitions = int(np.sum(s[1:] != s[:-1])) if len(s)>1 else 0
        change=np.r_[True,s[1:]!=s[:-1],True]; bounds=np.flatnonzero(change); durations=np.diff(bounds)
        return {"occupancy": (counts/counts.sum()).tolist(), "transitions": transitions,
                "transitions_per_year": float(transitions/(len(s)/(252 if frequency=='daily' else 52))),
                "duration_mean_observations":float(durations.mean()),"duration_median_observations":float(np.median(durations))}
    entropy = -(filtered_ordered*np.log(np.clip(filtered_ordered, 1e-15, 1))).sum(axis=1)
    return {"frequency": frequency, "rows": int(len(features)), "training_rows": int(is_train.sum()),
            "validation_rows": int((~is_train).sum()), "best_restart": int(restarts[np.nanargmax([r['training_loglik'] if r['training_loglik'] is not None else -np.inf for r in restarts])]["seed"]),
            "restarts": restarts, "state_realized_variance_ordered": state_rv[order].tolist(),
            "restart_loglik_range":float(max(r["training_loglik"] for r in restarts if r["training_loglik"] is not None)-min(r["training_loglik"] for r in restarts if r["training_loglik"] is not None)),
            "train_states": state_summary(np.asarray(is_train)), "validation_states": state_summary(~np.asarray(is_train)),
            "posterior_entropy_mean_validation": float(entropy[~np.asarray(is_train)].mean()),
            "validation_max_probability_rates": {str(t): float((filtered_ordered[~np.asarray(is_train)].max(axis=1)>=t).mean()) for t in (0.95,0.99,0.999)},
            "horizons": h_metrics, "feature_transform": {"lower": x_transform.lower.to_dict(), "upper": x_transform.upper.to_dict(), "mean": x_transform.mean.to_dict(), "scale": x_transform.scale.to_dict()},
            "dates": [str(features.index.min().date()), str(features.index.max().date())],
            "posterior_frame": pd.DataFrame(terms.reshape(len(features), 9), index=features.index,
                columns=[f"p_{label}_{state}" for label in ("current","h1","h2") for state in ("low","intermediate","high")])}


class DirectSimplexExposureTransform:
    """Bijective ALR simplex (K-1 raw coordinates) plus sigmoid exposure."""
    def __init__(self, sleeves=12): self.sleeves = int(sleeves)

    def forward(self, raw):
        import torch
        if raw.shape[-1] != self.sleeves: raise ValueError("raw dimension must be K-1 allocation coordinates plus exposure")
        logits = torch.cat([raw[..., :self.sleeves-1], torch.zeros_like(raw[..., :1])], dim=-1)
        weights = torch.softmax(logits, dim=-1)
        exposure = torch.sigmoid(raw[..., -1:])
        log_abs_det = torch.log(weights.clamp_min(1e-30)).sum(dim=-1, keepdim=True)
        log_abs_det += torch.log(exposure.clamp_min(1e-30)) + torch.log((1-exposure).clamp_min(1e-30))
        return weights, exposure, log_abs_det

    def forward_numpy(self, raw: np.ndarray):
        raw=np.asarray(raw,float)
        logits=np.concatenate([raw[..., :self.sleeves-1], np.zeros_like(raw[..., :1])],axis=-1)
        logits-=logits.max(axis=-1,keepdims=True); weights=np.exp(logits); weights/=weights.sum(axis=-1,keepdims=True)
        exposure=1/(1+np.exp(-raw[..., -1:]))
        jac=np.log(np.clip(weights,1e-300,None)).sum(axis=-1,keepdims=True)
        jac+=np.log(np.clip(exposure,1e-300,None))+np.log(np.clip(1-exposure,1e-300,None))
        return weights,exposure,jac


def interval_reward(daily_risky_returns: np.ndarray, daily_rf: np.ndarray, exposure: float,
                    turnover: float, cost_rate=0.001, gamma=5.0) -> float:
    """Sum [log gross - gamma/2 * net_simple^2], charging execution cost once."""
    risky, rf = np.asarray(daily_risky_returns,float), np.asarray(daily_rf,float)
    net = exposure*risky + (1-exposure)*rf
    net = net.copy(); net[0] -= cost_rate*turnover
    if np.any(1+net <= 0): raise ValueError("nonpositive gross wealth")
    return float(np.sum(np.log1p(net) - 0.5*gamma*net**2))


def decision_calendar(dates: pd.DatetimeIndex, frequency: str,
                      anchor="1991-01-07") -> pd.DatetimeIndex:
    """First tradable date after completed ISO week; global biweekly anchor never resets."""
    assert_development_dates(dates, "decision calendar")
    iso = dates.isocalendar(); keys = list(zip(iso.year, iso.week))
    starts = [dates[i] for i in range(1,len(dates)) if keys[i] != keys[i-1]]
    out = pd.DatetimeIndex(starts)
    if frequency == "weekly": return out
    if frequency != "biweekly": raise ValueError("frequency must be weekly or biweekly")
    anchor_ts = pd.Timestamp(anchor)
    return out[((out-anchor_ts).days//7) % 2 == 0]


def shrinkage_covariance(returns: np.ndarray, responsibilities: np.ndarray | None = None):
    """PSD Ledoit-Wolf estimate; soft case uses weighted pseudo-observations and reports ESS."""
    x = np.asarray(returns,float)
    if responsibilities is None:
        lw = LedoitWolf().fit(x); ess = float(len(x))
    else:
        w = np.asarray(responsibilities,float); w = w/np.sum(w)
        ess = float(1/np.sum(w*w)); mu = np.sum(w[:,None]*x,axis=0)
        # Weighted pseudo-sample preserves the soft covariance scale passed to Ledoit-Wolf.
        pseudo = (x-mu)*np.sqrt(np.maximum(w*len(x), 0))[:,None]
        lw = LedoitWolf(assume_centered=True).fit(pseudo)
    cov = (lw.covariance_ + lw.covariance_.T)/2
    eig = np.linalg.eigvalsh(cov)
    if eig.min() < -1e-12: raise AssertionError("covariance is not PSD")
    return cov, {"effective_sample_size": ess, "shrinkage": float(lw.shrinkage_), "min_eigenvalue": float(eig.min())}


def long_only_gmv(covariance: np.ndarray) -> np.ndarray:
    cov = np.asarray(covariance,float); n=len(cov)
    objective_cov=cov/max(float(np.mean(np.diag(cov))),1e-18)  # scale invariant conditioning only
    res = minimize(lambda w: float(w@objective_cov@w), np.full(n,1/n), method="SLSQP",
                   bounds=[(0,1)]*n, constraints={"type":"eq","fun":lambda w:w.sum()-1},
                   options={"ftol":1e-12,"maxiter":1000})
    if not res.success: raise RuntimeError(f"GMV optimization failed: {res.message}")
    w=np.clip(res.x,0,1); return w/w.sum()


def build_common_market_features(vw: pd.DataFrame, market: pd.Series) -> dict[str, pd.DataFrame]:
    """F1-F3 observable market blocks; previous holdings/exposure are runtime state fields."""
    assert_development_dates(vw,"common feature input"); r2=vw.pow(2)
    dep=_dependence_features(vw); wealth=(1+market).cumprod(); peak=wealth.cummax()
    f1=pd.DataFrame(index=vw.index)
    for col in INDUSTRIES: f1[f"{col}_vol21"]=np.sqrt(r2[col].rolling(21).mean()*252)
    f1["market_vol21"]=np.sqrt(market.pow(2).rolling(21).mean()*252)
    f1["market_vol63"]=np.sqrt(market.pow(2).rolling(63).mean()*252)
    f1=f1.join(dep); f1["market_drawdown"] = wealth/peak-1
    f2=f1.copy()
    for col in INDUSTRIES: f2[f"{col}_momentum21"]=(1+vw[col]).rolling(21).apply(np.prod,raw=True)-1
    f2["market_momentum63"]=(1+market).rolling(63).apply(np.prod,raw=True)-1
    f3=f2.copy(); f3["market_momentum21"]=(1+market).rolling(21).apply(np.prod,raw=True)-1
    # Causal RiskMetrics-style forecast: today's field forecasts tomorrow from returns through today.
    var=np.full(len(market),np.nan); var[0]=float(market.iloc[:21].var())
    for i in range(1,len(market)): var[i]=.94*var[i-1]+.06*float(market.iloc[i])**2
    f3["conditional_vol_ewma94"]=np.sqrt(252*np.maximum(var,0))
    underwater=(wealth<peak).to_numpy(); days=np.zeros(len(wealth),float)
    for i in range(1,len(days)): days[i]=days[i-1]+1 if underwater[i] else 0
    f3["days_under_water"]=days
    return {"F1":f1,"F2":f2,"F3":f3}


def feature_audit(frame: pd.DataFrame, market: pd.Series) -> dict[str,Any]:
    train=frame.index<=pd.Timestamp("2013-12-31"); val=~train
    transform=fit_train_transform(frame.loc[train].dropna())
    rows=[]
    for col in frame:
        tr=frame.loc[train,col]; va=frame.loc[val,col]
        rows.append({"feature":col,"train_coverage":float(tr.notna().mean()),"validation_coverage":float(va.notna().mean()),
          "near_zero_variance":bool(tr.var()<1e-12),"train_p01":float(tr.quantile(.01)),"train_p50":float(tr.quantile(.5)),"train_p99":float(tr.quantile(.99)),
          "validation_out_of_range_rate":float(((va<transform.lower[col])|(va>transform.upper[col])).mean()),
          "same_day_market_return_correlation":float(tr.corr(market.loc[tr.index])),
          "next_day_market_return_correlation":float(tr.corr(market.shift(-1).loc[tr.index])),
          "clip_lower":float(transform.lower[col]),"clip_upper":float(transform.upper[col]),
          "role":"market_predictor"})
    corr=frame.loc[train].corr(); high=[]
    for i,a in enumerate(corr.columns):
        for b in corr.columns[i+1:]:
            if abs(corr.loc[a,b])>.98: high.append({"a":a,"b":b,"correlation":float(corr.loc[a,b])})
    return {"rows":rows,"absolute_correlation_above_0.98":high,
            "runtime_policy_state_fields":[{"feature":f"previous_weight_{c}","role":"required_policy_state"} for c in INDUSTRIES]+[{"feature":"previous_total_exposure","role":"required_policy_state"}]}


def compose_treatment_observations(base_r0: np.ndarray, base_r1: np.ndarray,
                                   posterior: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Fail-closed R0/R1 contract: nine slots are the sole treatment difference."""
    b0=np.asarray(base_r0,float); b1=np.asarray(base_r1,float); p=np.asarray(posterior,float)
    if not np.array_equal(b0,b1): raise AssertionError("R0/R1 base feature arrays differ")
    if p.shape[:-1]!=b0.shape[:-1] or p.shape[-1]!=9: raise ValueError("posterior must provide nine channels")
    if not np.isfinite(p).all() or not np.allclose(p.reshape(-1,3).sum(axis=1),1,atol=1e-8):
        raise ValueError("each current/h1/h2 posterior must normalize")
    return np.concatenate([b0,np.zeros_like(p)],axis=-1),np.concatenate([b1,p],axis=-1)


def write_manifest(paths: list[Path], destination: Path, extra: dict[str, Any] | None=None):
    payload={"schema":"four_cell_v2_diagnostic_manifest/v1","files":{
        str(p.relative_to(ROOT)).replace('\\','/'):{"sha256":sha256_file(p),"bytes":p.stat().st_size} for p in paths}}
    payload.update(extra or {}); destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(payload,indent=2,sort_keys=True),encoding="utf-8")
    return payload
