"""Causal data, feature, engine, and diagnostic primitives for the isolated bake-off."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, r2_score

ROOT = Path(__file__).resolve().parents[2]
TRAIN_END = pd.Timestamp("2013-12-31")
HARD_MAX = pd.Timestamp("2018-12-31")
STATES = ("calm_growth", "intermediate_transition", "stress")
INDUSTRIES = ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq",
              "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hard_guard(obj: Any, context: str, maximum: pd.Timestamp = HARD_MAX) -> None:
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        idx = pd.DatetimeIndex(obj.index)
    else:
        idx = pd.DatetimeIndex(obj)
    if len(idx) and idx.max() > maximum:
        raise ValueError(f"DATE GUARD: {context} contains prohibited {idx.max().date()}")


@dataclass(frozen=True)
class Transform:
    lower: pd.Series
    upper: pd.Series
    mean: pd.Series
    scale: pd.Series
    fit_end: str

    def apply(self, x: pd.DataFrame) -> pd.DataFrame:
        hard_guard(x, "transform input")
        return (x.clip(self.lower, self.upper, axis=1) - self.mean) / self.scale

    def to_dict(self) -> dict:
        return {"fit_end": self.fit_end, "lower": self.lower.to_dict(),
                "upper": self.upper.to_dict(), "mean": self.mean.to_dict(),
                "scale": self.scale.to_dict()}


def fit_transform(x: pd.DataFrame, fit_end: pd.Timestamp, q=(0.01, 0.99)) -> Transform:
    hard_guard(x, "transform fit frame")
    fit = x.loc[:fit_end]
    if fit.empty or fit.index.max() > TRAIN_END:
        raise ValueError("winsorization/scaling fit crossed training boundary")
    lo, hi = fit.quantile(q[0]), fit.quantile(q[1])
    clipped = fit.clip(lo, hi, axis=1)
    return Transform(lo, hi, clipped.mean(), clipped.std(ddof=0).replace(0, 1), str(fit.index.max().date()))


def load_inputs(cfg: dict) -> dict[str, Any]:
    data_root = ROOT / "artifacts" / "four_cell_v2" / "data"
    filt = [("date", ">=", pd.Timestamp(cfg["governance"]["train_start"])),
            ("date", "<=", HARD_MAX)]
    vw = pd.read_parquet(data_root / "industry_vw_simple_returns.parquet", filters=filt)
    factors = pd.read_parquet(data_root / "factors_daily.parquet", filters=filt)
    for x, name in ((vw, "industries"), (factors, "factors")):
        x.index = pd.DatetimeIndex(x.index, name="date")
        hard_guard(x, f"loaded {name}")
        if x.empty or x.index.max() != HARD_MAX:
            raise RuntimeError(f"unexpected {name} coverage")
    if list(vw.columns) != INDUSTRIES or not vw.index.equals(factors.index):
        raise RuntimeError("authoritative U0 panel contract changed")
    v = pd.read_parquet(ROOT / cfg["paths"]["vustx_returns"])
    v["date"] = pd.to_datetime(v["date"])
    v = v.set_index("date").sort_index()
    hard_guard(v, "loaded VUSTX")
    common = vw.index.intersection(v.index)
    if len(common) == 0:
        raise RuntimeError("empty U0/UB common calendar")
    u0_shadow = vw.loc[common]
    ub = u0_shadow.join(v[["vustx_total_return"]], how="inner")
    if ub.isna().any().any():
        raise RuntimeError("asset-return imputation would be required")
    return {"u0_native": vw, "u0_shadow": u0_shadow, "ub": ub,
            "factors_native": factors, "factors_common": factors.loc[common],
            "calendar_native": vw.index, "calendar_common": common,
            "calendar_dropped": vw.index.difference(common)}


def load_macro(dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    hard_guard(dates, "macro requested calendar")
    specs = {
        "VIXCLS": ("VIXCLS.csv", "log_vix_lag1"),
        "BAA10Y": ("BAA10Y.csv", "baa10y_lag1"),
        "T10Y2Y": ("T10Y2Y.csv", "t10y2y_lag1"),
    }
    root = ROOT / "data" / "raw" / "fred" / "four_cell_v2"
    out, meta = {}, {}
    for sid, (filename, label) in specs.items():
        raw = pd.read_csv(root / filename, parse_dates=["observation_date"]).set_index("observation_date")
        values = pd.to_numeric(raw[sid], errors="coerce")
        aligned = values.reindex(dates).ffill().shift(1)
        out[label] = np.log(aligned) if sid == "VIXCLS" else aligned
        meta[sid] = {"file": str((root / filename).relative_to(ROOT)),
                     "sha256": sha256_file(root / filename), "lag": "past-only ffill then one trading-day shift",
                     "first": str(values.index.min().date()), "last": str(values.index.max().date())}
    frame = pd.DataFrame(out, index=dates)
    if frame.iloc[1:].isna().any().any():
        raise RuntimeError("unexpected macro gap")
    return frame, meta


def _dependence(vw: pd.DataFrame, window=63) -> pd.DataFrame:
    a = vw.to_numpy(float)
    corr = np.full(len(a), np.nan); pc1 = np.full(len(a), np.nan)
    for i in range(window - 1, len(a)):
        cov = np.cov(a[i-window+1:i+1], rowvar=False, ddof=1)
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-18))
        cm = cov / np.outer(sd, sd)
        corr[i] = cm[np.triu_indices_from(cm, 1)].mean()
        eig = np.linalg.eigvalsh(cov)
        pc1[i] = eig[-1] / max(eig.sum(), 1e-18)
    return pd.DataFrame({"avg_industry_correlation_63d": corr,
                         "pc1_covariance_share_63d": pc1}, index=vw.index)


def build_weekly_features(vw: pd.DataFrame, market_simple: pd.Series,
                          vustx_simple: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    for x, n in ((vw, "industries"), (market_simple, "market"), (vustx_simple, "VUSTX")):
        hard_guard(x, f"feature input {n}")
    common = vw.index.intersection(market_simple.index).intersection(vustx_simple.index)
    vw, market_simple, vustx_simple = vw.loc[common], market_simple.loc[common], vustx_simple.loc[common]
    mlog, blog = np.log1p(market_simple), np.log1p(vustx_simple)
    dep = _dependence(vw)
    iso = common.isocalendar()
    keys = pd.Series(list(zip(iso.year, iso.week)), index=common)
    rows = []
    for _, positions in keys.groupby(keys, sort=False).groups.items():
        ix = pd.DatetimeIndex(positions)
        mr, br = mlog.loc[ix], blog.loc[ix]
        rows.append({"date": ix[-1], "market_log_return_1w": mr.sum(),
                     "vustx_log_return_1w": br.sum(), "market_rv_1w": mr.pow(2).sum(),
                     "market_down_1w": mr.where(mr < 0, 0).pow(2).sum(), "n_days": len(ix),
                     "avg_industry_correlation_63d": dep.loc[ix[-1], "avg_industry_correlation_63d"],
                     "pc1_covariance_share_63d": dep.loc[ix[-1], "pc1_covariance_share_63d"],
                     **{f"industry_{c}_log_return_1w": float(np.log1p(vw.loc[ix, c]).sum()) for c in INDUSTRIES}})
    w = pd.DataFrame(rows).set_index("date")
    f = pd.DataFrame(index=w.index)
    f["market_log_return_1w"] = w["market_log_return_1w"]
    f["market_log_return_4w"] = w["market_log_return_1w"].rolling(4).sum()
    f["log_market_rv_1w"] = np.log(w["market_rv_1w"].clip(lower=1e-12))
    rv4, n4 = w["market_rv_1w"].rolling(4).sum(), w["n_days"].rolling(4).sum()
    f["log_market_rv_4w"] = np.log(rv4.clip(lower=1e-12))
    f["market_rv_ratio_1w_4w"] = ((w["market_rv_1w"] / w["n_days"]) /
                                           (rv4 / n4).clip(lower=1e-12))
    f["market_downside_variance_share_4w"] = w["market_down_1w"].rolling(4).sum() / rv4.clip(lower=1e-12)
    f["avg_industry_correlation_63d"] = w["avg_industry_correlation_63d"]
    f["pc1_covariance_share_63d"] = w["pc1_covariance_share_63d"]
    f["vustx_log_return_1w"] = w["vustx_log_return_1w"]
    f["market_minus_vustx_log_return_4w"] = (w["market_log_return_1w"] - w["vustx_log_return_1w"]).rolling(4).sum()
    target = pd.DataFrame(index=w.index)
    target["market_log_return"] = w["market_log_return_1w"]
    target["vustx_log_return"] = w["vustx_log_return_1w"]
    target["stock_bond_spread"] = target["market_log_return"] - target["vustx_log_return"]
    target["market_variance_annualized"] = w["market_rv_1w"] / w["n_days"] * 252.0
    target["market_downside_event_basis"] = w["market_down_1w"] / w["n_days"] * 252.0
    for c in INDUSTRIES:
        target[c] = w[f"industry_{c}_log_return_1w"]
    valid = f.notna().all(axis=1)
    f, target = f.loc[valid], target.loc[valid]
    hard_guard(f, "weekly feature frame")
    return f, target


def gauss_logb(x: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    return np.stack([-0.5 * (np.sum((x-m)**2/v, axis=1) + np.sum(np.log(2*np.pi*v)))
                     for m, v in zip(mu, var)], axis=1)


def t_logb(x: np.ndarray, mu: np.ndarray, var: np.ndarray, nu: np.ndarray) -> np.ndarray:
    from scipy.special import gammaln
    d = x.shape[1]; out = []
    for m, v, n in zip(mu, var, nu):
        q = np.sum((x-m)**2/v, axis=1)
        out.append(gammaln((n+d)/2)-gammaln(n/2)-.5*d*np.log(n*np.pi)-.5*np.log(v).sum()
                   -.5*(n+d)*np.log1p(q/n))
    return np.stack(out, axis=1)


def forward_filter(logb: np.ndarray, pi: np.ndarray, a_seq: np.ndarray) -> tuple[np.ndarray, float]:
    t, k = logb.shape; alpha = np.empty((t, k)); ll = 0.0
    loga = np.log(np.clip(pi, 1e-300, 1)) + logb[0]
    z = logsumexp(loga); alpha[0] = np.exp(loga-z); ll += z
    for i in range(1, t):
        pred = alpha[i-1] @ a_seq[i]
        loga = np.log(np.clip(pred, 1e-300, 1)) + logb[i]
        z = logsumexp(loga); alpha[i] = np.exp(loga-z); ll += z
    return alpha, float(ll)


def constant_a_seq(a: np.ndarray, n: int) -> np.ndarray:
    return np.repeat(np.asarray(a)[None], n, axis=0)


@dataclass
class EngineFit:
    name: str
    model: Any
    transform: Transform
    feature_columns: list[str]
    raw_order: np.ndarray
    beliefs: pd.DataFrame
    hard_raw: np.ndarray
    hard_aligned: np.ndarray
    transition: np.ndarray
    emission_mu: np.ndarray
    emission_var: np.ndarray
    objective: float
    objective_name: str
    best_seed: int
    restart_records: list[dict]
    hyperparameters: dict
    convergence: dict


def _align_order(prob: np.ndarray, raw_features: pd.DataFrame, train_mask: np.ndarray) -> np.ndarray:
    # Risk, downside, and signed return enter symmetrically after training-only standardization.
    score = []
    for k in range(3):
        w = prob[train_mask, k]; w = w / max(w.sum(), 1e-12)
        risk = float(w @ raw_features.loc[train_mask, "log_market_rv_4w"].to_numpy())
        down = float(w @ raw_features.loc[train_mask, "market_downside_variance_share_4w"].to_numpy())
        signed = float(w @ raw_features.loc[train_mask, "market_log_return_4w"].to_numpy())
        score.append(risk + down - signed)
    return np.argsort(score)


def align_agreement(reference: np.ndarray, other: np.ndarray) -> float:
    cm = np.zeros((3, 3), int)
    for a, b in zip(reference, other): cm[a, b] += 1
    row, col = linear_sum_assignment(-cm)
    mapping = {c: r for r, c in zip(row, col)}
    aligned = np.array([mapping[x] for x in other])
    return float(np.mean(aligned == reference))


def _transition_matrix_tvtp(model, z: np.ndarray) -> np.ndarray:
    out = np.empty((3, 3))
    for i in range(3):
        logits = model.b0[i] + model.b[i] @ z
        logits -= logits.max(); e = np.exp(logits); out[i] = e/e.sum()
    return out


def _online_jump(x: np.ndarray, mu: np.ndarray, lam: float, temperature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x); costs = np.empty((n, 3)); beliefs = np.empty((n, 3)); labels = np.empty(n, int)
    losses = ((x[:, None, :] - mu[None, :, :])**2).sum(axis=2)
    costs[0] = losses[0]
    for t in range(n):
        if t:
            costs[t] = losses[t] + np.min(costs[t-1][:, None] + lam*(1-np.eye(3)), axis=0)
        logits = -(costs[t]-costs[t].min())/temperature
        logits -= logits.max(); e = np.exp(logits); beliefs[t] = e/e.sum(); labels[t] = int(costs[t].argmin())
    return beliefs, labels, costs


def fit_one_engine(name: str, features: pd.DataFrame, macro_weekly: pd.DataFrame,
                   fit_end: pd.Timestamp, restarts: list[int], max_iter: int,
                   hyper: dict) -> EngineFit:
    from src.regime_engines import StudentTHMMDiagonal, TVTPGaussianHMM, StatisticalJumpModel
    cols = list(hyper.get("features", features.columns))
    raw = features[cols]
    tf = fit_transform(raw, fit_end)
    x = tf.apply(raw).to_numpy(float)
    train = raw.index <= fit_end
    xtr = x[train]
    ztf = fit_transform(macro_weekly, fit_end)
    z = ztf.apply(macro_weekly).to_numpy(float)
    records, candidates = [], []
    if name == "E1_gaussian_hmm":
        from src.regimes import GaussianHMMDiagonal
        for seed in restarts:
            try:
                m = GaussianHMMDiagonal(3, n_iter=max_iter, tol=1e-5, random_state=seed).fit(xtr)
                p, ll = forward_filter(gauss_logb(xtr, m.mu, m.var), m.pi, constant_a_seq(m.A, len(xtr)))
                candidates.append((ll, seed, m, p)); records.append({"seed":seed,"objective":ll,"failure":None})
            except Exception as e: records.append({"seed":seed,"objective":None,"failure":f"{type(e).__name__}: {e}"})
        best = max(candidates, key=lambda q:q[0]); objective, seed, model, _ = best
        logb = gauss_logb(x, model.mu, model.var); raw_p, _ = forward_filter(logb, model.pi, constant_a_seq(model.A, len(x)))
        aseq = constant_a_seq(model.A, len(x)); nu = None
    elif name == "E2_student_t_hmm":
        for seed in restarts:
            try:
                m = StudentTHMMDiagonal(3, n_iter=max_iter, tol=1e-5, random_state=seed, nu_min=2.1).fit(xtr)
                p = m.filtered(xtr); ll = m.score(xtr)
                candidates.append((ll, seed, m, p)); records.append({"seed":seed,"objective":ll,"failure":None,"nu":m.nu.tolist()})
            except Exception as e: records.append({"seed":seed,"objective":None,"failure":f"{type(e).__name__}: {e}"})
        objective, seed, model, _ = max(candidates, key=lambda q:q[0])
        raw_p = model.filtered(x); aseq = constant_a_seq(model.A, len(x)); nu = model.nu.copy()
    elif name == "E3_gaussian_tvtp_hmm":
        ridge = float(hyper["ridge"])
        for seed in restarts:
            try:
                m = TVTPGaussianHMM(3, n_iter=max_iter, tol=1e-4, random_state=seed, beta_l2=ridge).fit(xtr, z[train])
                p = m.filtered(xtr, z[train]); ll = m.score(xtr, z[train])
                candidates.append((ll, seed, m, p)); records.append({"seed":seed,"objective":ll,"failure":None})
            except Exception as e: records.append({"seed":seed,"objective":None,"failure":f"{type(e).__name__}: {e}"})
        objective, seed, model, _ = max(candidates, key=lambda q:q[0])
        raw_p = model.filtered(x, z); aseq = model._A_seq(z); nu = None
    elif name == "E4_causal_jump":
        lam, temp = float(hyper["lambda"]), float(hyper["temperature"])
        for seed in restarts:
            try:
                m = StatisticalJumpModel(3, lam=lam, n_iter=max_iter, random_state=seed).fit(xtr)
                occupancy = np.bincount(m.labels_, minlength=3)/len(m.labels_)
                valid = bool(np.min(occupancy) >= 0.03)
                rec = {"seed":seed,"objective":float(m.objective_),"failure":None,"occupancy":occupancy.tolist(),"nondegenerate":valid}
                records.append(rec)
                if valid:
                    onehot = np.eye(3)[m.labels_]
                    candidates.append((-float(m.objective_), seed, m, onehot))
            except Exception as e: records.append({"seed":seed,"objective":None,"failure":f"{type(e).__name__}: {e}"})
        if not candidates: raise RuntimeError("all jump restarts degenerate or failed")
        neg_obj, seed, model, _ = max(candidates, key=lambda q:q[0]); objective = -neg_obj
        raw_p, raw_labels, costs = _online_jump(x, model.mu, lam, temp)
        aseq = constant_a_seq(model.A, len(x)); nu = None
    else:
        raise ValueError(name)
    if not candidates: raise RuntimeError(f"all restarts failed for {name}")
    order = _align_order(raw_p, features, train)
    aligned = raw_p[:, order]
    # Forecasts are generated from filtered/online current beliefs only.
    blocks = [aligned]
    for h in range(1, 5):
        ph = []
        for t in range(len(x)):
            if name == "E3_gaussian_tvtp_hmm":
                a = _transition_matrix_tvtp(model, z[t])[np.ix_(order, order)]
            else:
                a = aseq[t][np.ix_(order, order)]
            ph.append(aligned[t] @ np.linalg.matrix_power(a, h))
        blocks.append(np.asarray(ph))
    columns = [f"p_{h}_{s}" for h in ("current", "h1", "h2", "h3", "h4") for s in STATES]
    beliefs = pd.DataFrame(np.concatenate(blocks, axis=1), index=features.index, columns=columns)
    if not np.allclose(beliefs.to_numpy().reshape(len(beliefs), 5, 3).sum(axis=2), 1, atol=1e-9):
        raise RuntimeError("probability normalization failure")
    hard_raw = np.argmax(raw_p, axis=1)
    inverse = np.empty(3, int); inverse[order] = np.arange(3)
    hard_aligned = inverse[hard_raw]
    train_ref = hard_raw[train]
    for rec, cand in zip([r for r in records if r["failure"] is None], candidates):
        if cand[3] is not None:
            rec["aligned_path_agreement_to_best"] = align_agreement(train_ref, np.argmax(cand[3], axis=1))
    trans = (np.mean(aseq[train], axis=0) if name == "E3_gaussian_tvtp_hmm" else model.A)[np.ix_(order, order)]
    mu = model.mu[order]; var = model.var[order]
    convergence = {"successful_restarts":len(candidates), "failed_restarts":sum(r["failure"] is not None for r in records),
                   "objective_min":float(min(r["objective"] for r in records if r["objective"] is not None)),
                   "objective_max":float(max(r["objective"] for r in records if r["objective"] is not None))}
    if nu is not None: convergence["degrees_of_freedom_ordered"] = nu[order].tolist()
    return EngineFit(name, model, tf, cols, order, beliefs, hard_raw, hard_aligned, trans, mu, var,
                     float(objective), "jump_penalized_distance" if name.startswith("E4") else "training_log_likelihood",
                     int(seed), records, {k:v for k,v in hyper.items() if k != "features"}, convergence)


def predictive_feature_log_density(fit: EngineFit, transformed_future: np.ndarray,
                                   probabilities: np.ndarray) -> np.ndarray:
    if fit.name == "E2_student_t_hmm":
        nu = np.asarray(fit.convergence["degrees_of_freedom_ordered"])
        logb = t_logb(transformed_future, fit.emission_mu, fit.emission_var, nu)
    else:
        logb = gauss_logb(transformed_future, fit.emission_mu, fit.emission_var)
    return logsumexp(np.log(np.clip(probabilities, 1e-15, 1)) + logb, axis=1)


def state_run_stats(labels: np.ndarray) -> dict:
    labels = np.asarray(labels, int)
    change = np.r_[True, labels[1:] != labels[:-1], True]
    bounds = np.flatnonzero(change); durations = np.diff(bounds)
    counts = np.bincount(labels, minlength=3)
    return {"occupancy":(counts/counts.sum()).tolist(), "effective_n":counts.tolist(),
            "changes":int(np.sum(labels[1:] != labels[:-1])),
            "duration_mean":float(durations.mean()), "duration_median":float(np.median(durations)),
            "duration_q25":float(np.quantile(durations,.25)), "duration_q75":float(np.quantile(durations,.75)),
            "duration_q90":float(np.quantile(durations,.9)), "duration_max":int(durations.max())}


def belief_quality(p: np.ndarray) -> dict:
    p = np.asarray(p); mx = p.max(axis=1); ent = -(p*np.log(np.clip(p,1e-15,1))).sum(axis=1)
    return {"entropy_mean":float(ent.mean()), "entropy_median":float(np.median(ent)),
            "max_probability_mean":float(mx.mean()), "max_probability_median":float(np.median(mx)),
            **{f"rate_ge_{str(q).replace('.','_')}":float((mx>=q).mean()) for q in (.9,.95,.99,.999)}}


def calibration_stats(y: np.ndarray, p: np.ndarray) -> dict:
    from scipy.optimize import minimize
    p=np.clip(np.asarray(p),1e-8,1-1e-8); y=np.asarray(y)
    z=np.log(p/(1-p)); x=np.c_[np.ones(len(z)),z]
    res=minimize(lambda b:float(np.sum(np.logaddexp(0,x@b)-y*(x@b))),np.array([0.,1.]),method="BFGS")
    bins=pd.qcut(pd.Series(p),q=min(10,len(np.unique(p))),duplicates="drop")
    rel=pd.DataFrame({"p":p,"y":y,"bin":bins}).groupby("bin",observed=True).agg(predicted=("p","mean"),observed=("y","mean"),n=("y","size"))
    resolution=float(np.average((rel.observed-y.mean())**2,weights=rel.n))
    return {"calibration_intercept":float(res.x[0]),"calibration_slope":float(res.x[1]),
            "sharpness":float(np.var(p)),"resolution":resolution,
            "reliability":rel.reset_index(drop=True).to_dict("records")}


def fit_incremental_probes(features: pd.DataFrame, fit: EngineFit, targets: pd.DataFrame,
                           threshold: float) -> list[dict]:
    p = fit.beliefs[[f"p_h1_{s}" for s in STATES]]
    common = features.index.intersection(p.index).intersection(targets.index)
    x = fit_transform(features.loc[common], TRAIN_END).apply(features.loc[common]).to_numpy()
    rp = p.loc[common].to_numpy(); train = common <= TRAIN_END; val = common > TRAIN_END
    out=[]
    event_source=targets["market_variance_annualized"].shift(-1)
    event_target=(event_source>threshold).astype(float).where(event_source.notna())
    spread_source=targets["stock_bond_spread"].shift(-1)
    spread_target=(spread_source>0).astype(float).where(spread_source.notna())
    specifications=[("future_high_vol","binary",event_target),
                    ("future_log_variance","continuous",np.log(targets["market_variance_annualized"].shift(-1))),
                    ("future_stock_beats_bond","binary",spread_target)]
    for label,kind,yseries in specifications:
        y=yseries.loc[common].to_numpy(); valid=np.isfinite(y); tr=train&valid; va=val&valid
        if kind=="binary":
            a=LogisticRegression(C=1,random_state=0,max_iter=1000).fit(x[tr],y[tr])
            b=LogisticRegression(C=1,random_state=0,max_iter=1000).fit(np.c_[x[tr],rp[tr]],y[tr])
            pa=a.predict_proba(x[va])[:,1]; pb=b.predict_proba(np.c_[x[va],rp[va]])[:,1]
            out.append({"engine":fit.name,"target":label,"base_brier":brier_score_loss(y[va],pa),
                        "plus_regime_brier":brier_score_loss(y[va],pb),"incremental_brier":brier_score_loss(y[va],pb)-brier_score_loss(y[va],pa),
                        "base_log_loss":log_loss(y[va],pa),"plus_regime_log_loss":log_loss(y[va],pb),
                        "incremental_log_loss":log_loss(y[va],pb)-log_loss(y[va],pa)})
        else:
            a=Ridge(alpha=1).fit(x[tr],y[tr]); b=Ridge(alpha=1).fit(np.c_[x[tr],rp[tr]],y[tr])
            pa=a.predict(x[va]); pb=b.predict(np.c_[x[va],rp[va]])
            out.append({"engine":fit.name,"target":label,"base_mse":float(np.mean((y[va]-pa)**2)),
                        "plus_regime_mse":float(np.mean((y[va]-pb)**2)),"base_oos_r2":r2_score(y[va],pa),
                        "plus_regime_oos_r2":r2_score(y[va],pb),"incremental_oos_r2":r2_score(y[va],pb)-r2_score(y[va],pa)})
    return out
