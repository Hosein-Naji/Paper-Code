"""Runtime-only panel and environment for the user-launched RL screen.

Do not import this module from preparation/static-check code. It deliberately mirrors the
canonical weekly reward, target-to-target turnover, 10 bp costs, and 52-decision episodes while
allowing U0 (12 sleeves) and UB (13 sleeves) to share one implementation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAIN_END = pd.Timestamp("2013-12-31")
HARD_MAX = pd.Timestamp("2018-12-31")
INDUSTRIES = ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq",
              "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]
MARKET_COLUMNS = ([f"{c}_vol21" for c in INDUSTRIES] +
                  ["market_vol21", "market_vol63", "avg_corr_63", "pc1_share_63", "market_drawdown"])


def _guard(index, context):
    index = pd.DatetimeIndex(index)
    if len(index) and index.max() > HARD_MAX:
        raise ValueError(f"DATE GUARD: {context} crossed 2018-12-31")


def _digest(panel):
    h = hashlib.sha256()
    for key in ("market_obs", "regime_obs", "returns", "rf", "starts", "ends"):
        h.update(np.ascontiguousarray(panel[key]).tobytes())
    h.update(json.dumps({"sleeves": panel["sleeves"], "obs_dim": panel["obs_dim"]},
                        sort_keys=True).encode())
    return h.hexdigest()


def build_panels(config):
    """Build U0/UB panels with predicate pushdown and completed-week signal timing."""
    data_root = ROOT / "artifacts" / "four_cell_v2" / "data"
    filters = [("date", ">=", pd.Timestamp(config["governance"]["train_start"])),
               ("date", "<=", HARD_MAX)]
    vw = pd.read_parquet(data_root / "industry_vw_simple_returns.parquet", filters=filters)
    factors = pd.read_parquet(data_root / "factors_daily.parquet", filters=filters)
    vw.index = pd.DatetimeIndex(vw.index, name="date")
    factors.index = pd.DatetimeIndex(factors.index, name="date")
    vustx = pd.read_parquet(ROOT / config["sources"]["vustx_returns"])
    vustx["date"] = pd.to_datetime(vustx["date"])
    vustx = vustx.set_index("date").sort_index()
    for frame, name in ((vw, "industries"), (factors, "factors"), (vustx, "VUSTX")):
        _guard(frame.index, name)
    common = vw.index.intersection(vustx.index)
    vw, factors, vustx = vw.loc[common], factors.loc[common], vustx.loc[common]
    from src.four_cell_v2_diagnostic import build_common_market_features, fit_train_transform, decision_calendar
    feature = build_common_market_features(vw, factors["market_total_return"])["F1"]
    if list(feature.columns) != MARKET_COLUMNS:
        raise AssertionError("canonical F1 market columns changed")
    transform = fit_train_transform(feature.loc[:TRAIN_END].dropna())
    scaled = transform.apply(feature)
    decisions = decision_calendar(common, "weekly")
    pos = {date: i for i, date in enumerate(common)}
    rows = []
    for decision in decisions:
        i = pos[decision]
        signal = common[i - 1]
        if np.isfinite(scaled.loc[signal].to_numpy()).all():
            rows.append({"decision": decision, "signal": signal, "start": i})
    dec = pd.DataFrame(rows)
    dec["end"] = list(dec.start.iloc[1:]) + [len(common)]
    dec["partition"] = np.where(dec.decision <= TRAIN_END, "train", "validation")
    train_ids = np.flatnonzero((dec.partition == "train").to_numpy())
    tail = int(config["rl"]["training_tail_weeks"])
    if len(train_ids) <= tail + 52:
        raise RuntimeError("training-only selection tail leaves too little learning data")
    learning_ids, selection_ids = train_ids[:-tail], train_ids[-tail:]
    validation_ids = np.flatnonzero((dec.partition == "validation").to_numpy())
    signal_dates = pd.DatetimeIndex(dec.signal)

    # Training-only state variance converts every engine's H1 belief to the same scalar semantic.
    old_target = pd.read_parquet(ROOT / "outputs" / "regime_allocator_bakeoff" /
                                 "future_rl_regime_block.parquet")
    if "signal_date" in old_target.columns:
        old_target = old_target.set_index("signal_date")
    _guard(old_target.index, "cached regime block")
    regime = {}
    scaler = {}
    for short, engine in (("E1", "E1_gaussian_hmm"), ("E2", "E2_student_t_hmm"),
                          ("E3", "E3_gaussian_tvtp_hmm")):
        belief = pd.read_parquet(ROOT / "outputs" / "regime_rl_screening" / "conventional" /
                                 "beliefs" / f"{engine}.parquet").set_index("signal_date")
        _guard(belief.index, f"{engine} beliefs")
        # The corrected conventional artifact already contains the comparable implied H1 variance.
        candidates = old_target[old_target.get("engine", pd.Series(index=old_target.index)).eq(engine)] \
            if "engine" in old_target.columns else pd.DataFrame()
        implied_column = "implied_h1_market_variance_annualized"
        if not candidates.empty and implied_column in candidates:
            raw = candidates[implied_column].reindex(signal_dates, method="ffill")
        else:
            # Reconstruct from weekly realized market variance and filtered current beliefs.
            market = factors["market_total_return"]
            iso = market.index.isocalendar(); keys = pd.Series(list(zip(iso.year, iso.week)), index=market.index)
            weekly_var = []
            for _, locs in keys.groupby(keys, sort=False).groups.items():
                dates = pd.DatetimeIndex(locs)
                weekly_var.append((dates[-1], float(np.square(market.loc[dates]).mean() * 252.0)))
            weekly_var = pd.Series(dict(weekly_var)).sort_index()
            common_b = belief.index.intersection(weekly_var.index)
            train = common_b <= TRAIN_END
            current = belief.loc[common_b, [c for c in belief if c.startswith("p_current_")]].to_numpy()
            y = weekly_var.loc[common_b].to_numpy()
            state_var = np.array([np.average(y[train], weights=current[train, k]) for k in range(3)])
            p1 = belief[[c for c in belief if c.startswith("p_h1_")]]
            raw = pd.Series(p1.to_numpy() @ state_var, index=belief.index).reindex(signal_dates, method="ffill")
        train_mask = dec.decision <= TRAIN_END
        mean = float(raw.loc[train_mask.to_numpy()].mean())
        scale = float(raw.loc[train_mask.to_numpy()].std(ddof=0))
        if not np.isfinite(scale) or scale <= 1e-12:
            raise RuntimeError(f"degenerate training-only regime scaler for {engine}")
        regime[short] = ((raw - mean) / scale).to_numpy(np.float32)
        scaler[short] = {"engine": engine, "mean": mean, "scale": scale,
                         "fit_end": str(TRAIN_END.date()), "training_only": True,
                         "semantic": config["rl"]["regime_semantic"]}

    base = {"dates": common, "rf": factors["risk_free_return"].to_numpy(np.float64),
            "decisions": dec, "market_obs": scaled.loc[signal_dates].to_numpy(np.float32),
            "starts": dec.start.to_numpy(int), "ends": dec.end.to_numpy(int),
            "learning_decisions": learning_ids, "selection_decisions": selection_ids,
            "validation_decisions": validation_ids, "regime_scalers": scaler,
            "signal_timing": "completed-week close t; first action/execution is next trading day t+1"}
    panels = {}
    for universe in ("U0", "UB"):
        sleeves = INDUSTRIES + (["VUSTX"] if universe == "UB" else [])
        returns = (vw if universe == "U0" else vw.join(vustx[["vustx_total_return"]]).rename(
            columns={"vustx_total_return": "VUSTX"}))[sleeves]
        panel = {**base, "universe": universe, "sleeves": sleeves,
                 "returns": returns.to_numpy(np.float64), "n_sleeves": len(sleeves),
                 "obs_dim": 17 + len(sleeves) + 1 + (1 if universe == "UB" else 0),
                 "regime_obs": regime if universe == "UB" else {}}
        panel["signature"] = _digest({**panel, "regime_obs": np.column_stack(list(regime.values()))
                                      if universe == "UB" else np.empty((len(dec), 0))})
        panels[universe] = panel
    return panels


class ScreeningEnv:
    """Dynamic-sleeve equivalent of the frozen FourCellV2Env."""
    def __init__(self, panel, config_id, seed=0, partition="learning", episode_decisions=52,
                 cost_rate=0.001, reward_gamma=5.0):
        self.panel, self.config_id = panel, config_id
        self.n = panel["n_sleeves"]
        self.obs_dim, self.action_dim = panel["obs_dim"], self.n + 1
        self.rng = np.random.default_rng(seed)
        self.episode_decisions = int(episode_decisions)
        self.cost_rate, self.reward_gamma = float(cost_rate), float(reward_gamma)
        key = {"learning": "learning_decisions", "selection": "selection_decisions",
               "validation": "validation_decisions"}[partition]
        self.decision_ids = np.asarray(panel[key], int)
        self.partition = partition
        self._reset_state()

    def _reset_state(self):
        self.prev_w = np.full(self.n, 1.0 / self.n); self.prev_e = 0.0
        self.ptr = self.offset = 0; self.span = 0

    def _observation(self):
        row = self.decision_ids[self.offset + self.ptr]
        parts = [self.panel["market_obs"][row], self.prev_w.astype(np.float32),
                 np.array([self.prev_e], np.float32)]
        if self.panel["universe"] == "UB":
            value = 0.0 if self.config_id == "RL_UB_BASE" else float(
                self.panel["regime_obs"][self.config_id[-2:]][row])
            parts.append(np.array([value], np.float32))
        obs = np.concatenate(parts).astype(np.float32)
        if len(obs) != self.obs_dim or not np.isfinite(obs).all():
            raise AssertionError("observation contract failed")
        return obs

    def reset(self, start=None):
        self._reset_state(); total = len(self.decision_ids); span = min(self.episode_decisions, total)
        if start is None:
            maximum = max(total - span, 0)
            self.offset = int(self.rng.integers(0, maximum + 1)) if maximum else 0
        else: self.offset = int(start)
        self.span = min(self.episode_decisions, total - self.offset)
        return self._observation()

    def step(self, action):
        action = np.asarray(action, float).reshape(-1)
        if len(action) != self.action_dim: raise ValueError("action dimension mismatch")
        weights = np.clip(action[:self.n], 0.0, None)
        weights = weights / weights.sum() if weights.sum() > 1e-12 else np.full(self.n, 1.0 / self.n)
        exposure = float(np.clip(action[-1], 0.0, 1.0))
        row = self.decision_ids[self.offset + self.ptr]
        start, end = int(self.panel["starts"][row]), int(self.panel["ends"][row])
        returns, rf = self.panel["returns"][start:end], self.panel["rf"][start:end]
        turnover = float(np.abs(exposure * weights - self.prev_e * self.prev_w).sum())
        gross = exposure * (returns @ weights) + (1.0 - exposure) * rf
        net = gross.copy(); net[0] -= self.cost_rate * turnover
        if np.any(1.0 + net <= 0): raise ValueError("nonpositive wealth")
        reward = float(np.sum(np.log1p(net) - 0.5 * self.reward_gamma * np.square(net)))
        self.prev_w, self.prev_e = weights, exposure; self.ptr += 1
        done = self.ptr >= self.span or self.offset + self.ptr >= len(self.decision_ids)
        obs = self._observation() if not done else np.zeros(self.obs_dim, np.float32)
        return obs, reward, done, False, {"row": row, "start": start, "end": end,
            "turnover": turnover, "weights": weights.copy(), "exposure": exposure,
            "gross_returns": gross, "net_returns": net,
            "costs": np.r_[self.cost_rate * turnover, np.zeros(max(0, len(net) - 1))]}

    def evaluate_policy(self, action_fn):
        self._reset_state(); self.offset = 0; self.span = len(self.decision_ids)
        obs = self._observation(); chunks = []; actions = []; rows = []; rewards = []
        while True:
            action = action_fn(obs)
            obs, reward, done, truncated, info = self.step(action)
            chunks.append(info); actions.append(np.r_[info["weights"], info["exposure"]])
            rewards.append(reward); rows.append(info["row"])
            if done or truncated: break
        daily_net = np.concatenate([x["net_returns"] for x in chunks])
        daily_gross = np.concatenate([x["gross_returns"] for x in chunks])
        costs = np.concatenate([x["costs"] for x in chunks])
        first, last = chunks[0]["start"], chunks[-1]["end"]
        action_array = np.asarray(actions)
        return {"daily_dates": self.panel["dates"][first:last], "daily_net_returns": daily_net,
                "daily_gross_returns": daily_gross, "daily_rf": self.panel["rf"][first:last],
                "daily_costs": costs, "rewards": np.asarray(rewards), "actions": action_array,
                "decision_rows": np.asarray(rows), "turnovers": np.asarray([x["turnover"] for x in chunks]),
                "log_wealth": float(np.log1p(daily_net).sum()),
                "mean_exposure": float(action_array[:, -1].mean()),
                "minimum_effective_assets": float((1 / np.square(action_array[:, :-1]).sum(axis=1)).min())}
