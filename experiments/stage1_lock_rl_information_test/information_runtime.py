"""Torch-free locked panel and environment for the four-arm information experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "stage1_lock_rl_information_test"
HARD_MAX = pd.Timestamp("2018-12-31")
TRAIN_END = pd.Timestamp("2013-12-31")
ARMS = ("R0_BASE", "R0_RAW", "R1_REGIME", "R1_BOTH")
SLEEVES = ("NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm",
           "Utils", "Shops", "Hlth", "Money", "Other", "VUSTX")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate_locks() -> dict:
    lock = json.loads((OUT / "stage1_final_lock.json").read_text(encoding="utf-8"))
    if lock["status"] != "STAGE1_CLOSED_RL_INFORMATION_TEST_FROZEN":
        raise ValueError("Stage-1 lock is not frozen")
    if Path(lock["canonical_project_root"]).resolve() != ROOT.resolve():
        raise ValueError("canonical root mismatch")
    if lock["hard_max_date"] != "2018-12-31":
        raise ValueError("date lock drift")
    for name, expected in lock["files"].items():
        path = OUT / name
        if not path.exists() or sha256(path) != expected:
            raise ValueError(f"locked artifact mismatch: {name}")
    registry = json.loads((OUT / "rl_registry_prepared.json").read_text(encoding="utf-8"))
    if registry["status"] != "frozen_not_executed" or registry["completed_jobs"] != 0:
        raise ValueError("prepared registry has unexpected execution state")
    for name, expected in registry["source_hashes"].items():
        path = ROOT / Path(name)
        if not path.exists() or sha256(path) != expected:
            raise ValueError(f"source code/config mismatch: {name}")
    universe = json.loads((OUT / "universe_lock.json").read_text(encoding="utf-8"))
    for name, expected in universe["source_hashes"].items():
        path = ROOT / Path(name)
        if not path.exists() or sha256(path) != expected:
            raise ValueError(f"universe source mismatch: {name}")
    return {"final_lock": lock, "registry": registry, "universe": universe,
            "lock_sha256": sha256(OUT / "stage1_final_lock.json")}


def _apply_transform(frame: pd.DataFrame, spec: dict, columns: list[str]) -> np.ndarray:
    x = frame[columns].astype(float)
    lo, hi = pd.Series(spec["lower"]), pd.Series(spec["upper"])
    mean, scale = pd.Series(spec["mean"]), pd.Series(spec["scale"])
    out = (x.clip(lo, hi, axis="columns") - mean) / scale
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("non-finite transformed observation block")
    return out.to_numpy(np.float32)


def build_locked_panel() -> dict:
    checked = validate_locks()
    provenance = json.loads((OUT / "stage1_signal_provenance.json").read_text(encoding="utf-8"))
    schema = json.loads((OUT / "observation_schema.json").read_text(encoding="utf-8"))
    signal = pd.read_csv(OUT / "stage1_signal_weekly.csv", parse_dates=["signal_date", "execution_date"])
    b = pd.read_csv(OUT / "base_feature_block_B.csv", parse_dates=["signal_date", "execution_date"]).set_index("signal_date")
    x = pd.read_csv(OUT / "raw_feature_block_X.csv", parse_dates=["signal_date", "execution_date"]).set_index("signal_date")
    for frame, label in ((signal, "signal"), (b.reset_index(), "B"), (x.reset_index(), "X")):
        for col in ("signal_date", "execution_date"):
            if pd.DatetimeIndex(frame[col]).max() > HARD_MAX:
                raise ValueError(f"{label} {col} crossed hard maximum")
    if signal.signal_date.duplicated().any() or signal.execution_date.duplicated().any():
        raise ValueError("duplicate signal or execution dates")
    signal = signal.set_index("signal_date")
    if not signal.index.equals(b.index) or not signal.index.equals(x.index):
        raise ValueError("B/X/z signal indexes differ")
    b_columns = provenance["B_order"]
    x_columns = provenance["feature_order"]
    B = _apply_transform(b, provenance["B_transform"], b_columns)
    X = _apply_transform(x, provenance["X_transform"], x_columns)
    z = signal[["z_t"]].to_numpy(np.float32)
    if np.any((z < 0) | (z > 1)) or not np.isfinite(z).all():
        raise ValueError("z is not a finite probability")

    filters = [("date", ">=", pd.Timestamp("1991-01-01")), ("date", "<=", HARD_MAX)]
    vw = pd.read_parquet(ROOT / "artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet", filters=filters)
    factors = pd.read_parquet(ROOT / "artifacts/four_cell_v2/data/factors_daily.parquet", filters=filters)
    v = pd.read_parquet(ROOT / "artifacts/regime_allocator_bakeoff/vustx_daily.parquet", filters=filters)
    vw.index = pd.DatetimeIndex(vw.index, name="date")
    factors.index = pd.DatetimeIndex(factors.index, name="date")
    v["date"] = pd.to_datetime(v["date"]); v = v.set_index("date").sort_index()
    for frame, name in ((vw, "industries"), (factors, "factors"), (v, "VUSTX")):
        if frame.index.max() > HARD_MAX:
            raise ValueError(f"{name} crossed hard maximum")
    common = vw.index.intersection(factors.index).intersection(v.index)
    returns = vw.loc[common, list(SLEEVES[:-1])].join(
        v.loc[common, ["vustx_total_return"]].rename(columns={"vustx_total_return": "VUSTX"}))
    if returns.isna().any().any() or list(returns.columns) != list(SLEEVES):
        raise ValueError("locked U1 return panel mismatch")
    rf = factors.loc[common, "risk_free_return"]
    positions = pd.Series(np.arange(len(common)), index=common)
    try:
        starts = positions.loc[pd.DatetimeIndex(signal.execution_date)].to_numpy(int)
    except KeyError as exc:
        raise ValueError("execution date not on U1 calendar") from exc
    ends = np.r_[starts[1:], len(common)].astype(int)
    if np.any(ends <= starts):
        raise ValueError("non-positive holding interval")
    train_ids = np.flatnonzero(signal.execution_date.to_numpy() <= np.datetime64("2013-12-31"))
    validation_ids = np.flatnonzero(signal.execution_date.to_numpy() >= np.datetime64("2014-01-01"))
    tail = int(checked["registry"]["hyperparameters"]["training_tail_weeks"])
    if len(train_ids) <= tail + 52:
        raise ValueError("training selection tail leaves insufficient learning observations")
    learning_ids, selection_ids = train_ids[:-tail], train_ids[-tail:]
    panel = {
        "dates": common, "returns": returns.to_numpy(np.float64), "rf": rf.to_numpy(np.float64),
        "signals": signal.index, "executions": pd.DatetimeIndex(signal.execution_date),
        "starts": starts, "ends": ends, "B": B, "X": X, "z": z,
        "learning_decisions": learning_ids, "selection_decisions": selection_ids,
        "validation_decisions": validation_ids, "sleeves": list(SLEEVES),
        "n_sleeves": 13, "obs_dim": 49, "action_dim": 14,
        "schema": schema, "lock_sha256": checked["lock_sha256"],
    }
    h = hashlib.sha256()
    for key in ("returns", "rf", "starts", "ends", "B", "X", "z"):
        h.update(np.ascontiguousarray(panel[key]).tobytes())
    h.update(json.dumps({"sleeves": panel["sleeves"], "obs_dim": 49, "action_dim": 14},
                        sort_keys=True).encode())
    panel["signature"] = h.hexdigest()
    return panel


class InformationEnv:
    """Same weekly reward/action semantics for all four information treatments."""
    def __init__(self, panel: dict, arm: str, seed=0, partition="learning",
                 episode_decisions=52, cost_rate=0.001, reward_gamma=5.0):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        self.panel, self.arm = panel, arm
        self.n = panel["n_sleeves"]
        self.obs_dim, self.action_dim = panel["obs_dim"], panel["action_dim"]
        self.rng = np.random.default_rng(seed)
        self.episode_decisions = int(episode_decisions)
        self.cost_rate, self.reward_gamma = float(cost_rate), float(reward_gamma)
        key = {"learning": "learning_decisions", "selection": "selection_decisions",
               "validation": "validation_decisions"}[partition]
        self.decision_ids = np.asarray(panel[key], int)
        self.partition = partition
        self._reset_state()

    def _reset_state(self):
        self.prev_w = np.full(self.n, 1 / self.n)
        self.prev_e = 0.0
        self.ptr = self.offset = self.span = 0

    def _observation(self):
        row = self.decision_ids[self.offset + self.ptr]
        use_x = self.arm in ("R0_RAW", "R1_BOTH")
        use_z = self.arm in ("R1_REGIME", "R1_BOTH")
        obs = np.concatenate([
            self.panel["B"][row],
            self.panel["X"][row] if use_x else np.zeros(17, np.float32),
            self.panel["z"][row] if use_z else np.zeros(1, np.float32),
            self.prev_w.astype(np.float32), np.array([self.prev_e], np.float32),
        ]).astype(np.float32)
        if len(obs) != 49 or not np.isfinite(obs).all():
            raise AssertionError("observation contract failed")
        return obs

    def reset(self, start=None):
        self._reset_state()
        total = len(self.decision_ids); span = min(self.episode_decisions, total)
        if start is None:
            maximum = max(total - span, 0)
            self.offset = int(self.rng.integers(0, maximum + 1)) if maximum else 0
        else:
            self.offset = int(start)
        self.span = min(self.episode_decisions, total - self.offset)
        return self._observation()

    def step(self, action):
        action = np.asarray(action, float).reshape(-1)
        if len(action) != 14:
            raise ValueError("action dimension mismatch")
        weights = np.clip(action[:13], 0.0, None)
        weights = weights / weights.sum() if weights.sum() > 1e-12 else np.full(13, 1 / 13)
        exposure = float(np.clip(action[-1], 0.0, 1.0))
        row = self.decision_ids[self.offset + self.ptr]
        start, end = int(self.panel["starts"][row]), int(self.panel["ends"][row])
        returns, rf = self.panel["returns"][start:end], self.panel["rf"][start:end]
        turnover = float(np.abs(exposure * weights - self.prev_e * self.prev_w).sum())
        gross = exposure * (returns @ weights) + (1 - exposure) * rf
        net = gross.copy(); net[0] -= self.cost_rate * turnover
        if np.any(1 + net <= 0):
            raise ValueError("nonpositive wealth")
        reward = float(np.sum(np.log1p(net) - 0.5 * self.reward_gamma * np.square(net)))
        self.prev_w, self.prev_e = weights, exposure
        self.ptr += 1
        done = self.ptr >= self.span or self.offset + self.ptr >= len(self.decision_ids)
        obs = self._observation() if not done else np.zeros(49, np.float32)
        return obs, reward, done, False, {
            "row": row, "start": start, "end": end, "turnover": turnover,
            "weights": weights.copy(), "exposure": exposure,
            "gross_returns": gross, "net_returns": net,
            "costs": np.r_[self.cost_rate * turnover, np.zeros(max(0, len(net) - 1))],
        }

    def evaluate_policy(self, action_fn):
        self._reset_state(); self.offset = 0; self.span = len(self.decision_ids)
        obs = self._observation(); chunks, actions, rows, rewards = [], [], [], []
        while True:
            action = action_fn(obs)
            obs, reward, done, truncated, info = self.step(action)
            chunks.append(info); actions.append(np.r_[info["weights"], info["exposure"]])
            rows.append(info["row"]); rewards.append(reward)
            if done or truncated:
                break
        first, last = chunks[0]["start"], chunks[-1]["end"]
        action_array = np.asarray(actions)
        return {
            "daily_dates": self.panel["dates"][first:last],
            "daily_net_returns": np.concatenate([c["net_returns"] for c in chunks]),
            "daily_gross_returns": np.concatenate([c["gross_returns"] for c in chunks]),
            "daily_rf": self.panel["rf"][first:last],
            "daily_costs": np.concatenate([c["costs"] for c in chunks]),
            "rewards": np.asarray(rewards), "actions": action_array,
            "decision_rows": np.asarray(rows),
            "turnovers": np.asarray([c["turnover"] for c in chunks]),
            "log_wealth": float(np.log1p(np.concatenate([c["net_returns"] for c in chunks])).sum()),
            "mean_exposure": float(action_array[:, -1].mean()),
        }
