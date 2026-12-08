"""Torch-free locked data, reward, action, and environment primitives."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "final_rl_bakeoff"
HARD_MAX = pd.Timestamp("2018-12-31")
TRAIN_END = pd.Timestamp("2013-12-31")
ARMS = ("R0", "R1")
CONFIGS = ("Q0_CORRECTED_CURRENT", "Q1_LOG", "Q2_LOG_CALIBRATED", "Q3_LOG_FEATURES", "Q4_TAIL_FEATURES")
SLEEVES = ("NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm",
           "Utils", "Shops", "Hlth", "Money", "Other", "VUSTX")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_registry() -> dict:
    registry = read_json(OUT / "config_registry.json")
    if registry["status"] != "FROZEN_PRE_EXECUTION" or registry["completed_rl_jobs"] != 0:
        raise ValueError("final bake-off registry is not frozen pre-execution")
    if Path(registry["canonical_project_root"]).resolve() != ROOT.resolve():
        raise ValueError("canonical project root mismatch")
    if registry["hard_max_date"] != "2018-12-31":
        raise ValueError("hard date lock drift")
    for name, expected in registry["source_hashes"].items():
        path = ROOT / Path(name)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"source hash mismatch: {name}")
    for name, expected in registry["artifact_hashes"].items():
        path = OUT / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"artifact hash mismatch: {name}")
    return registry


def _transform(frame: pd.DataFrame, spec: dict, columns: list[str]) -> np.ndarray:
    x = frame[columns].astype(float)
    lo, hi = pd.Series(spec["lower"]), pd.Series(spec["upper"])
    mean, scale = pd.Series(spec["mean"]), pd.Series(spec["scale"])
    out = (x.clip(lo, hi, axis="columns") - mean) / scale
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("non-finite transformed block")
    return out.to_numpy(np.float32)


def build_panel() -> dict:
    registry = validate_registry()
    feature_schema = read_json(OUT / "feature_schema.json")
    signal = pd.read_csv(OUT / "stage1_signal_weekly.csv", parse_dates=["signal_date", "execution_date"])
    base = pd.read_csv(OUT / "base_feature_block_B.csv", parse_dates=["signal_date", "execution_date"])
    compact = pd.read_csv(OUT / "compact_feature_block.csv", parse_dates=["signal_date", "execution_date"])
    for frame, label in ((signal, "signal"), (base, "base"), (compact, "compact")):
        if frame[["signal_date", "execution_date"]].max().max() > HARD_MAX:
            raise ValueError(f"{label} crossed 2018-12-31")
    idx = pd.DatetimeIndex(signal.signal_date)
    if not idx.equals(pd.DatetimeIndex(base.signal_date)) or not idx.equals(pd.DatetimeIndex(compact.signal_date)):
        raise ValueError("weekly feature indexes differ")
    B = _transform(base.set_index("signal_date"), feature_schema["base_transform"], feature_schema["base_columns"])
    F = _transform(compact.set_index("signal_date"), feature_schema["compact_transform"], feature_schema["compact_columns"])
    z_raw = signal.z_t.to_numpy(float)
    z = ((z_raw - feature_schema["z_transform"]["mean"]) / feature_schema["z_transform"]["scale"]).astype(np.float32)[:, None]

    filters = [("date", ">=", pd.Timestamp("1991-01-01")), ("date", "<=", HARD_MAX)]
    industries = pd.read_parquet(ROOT / "artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet", filters=filters)
    factors = pd.read_parquet(ROOT / "artifacts/four_cell_v2/data/factors_daily.parquet", filters=filters)
    vustx = pd.read_parquet(ROOT / "artifacts/regime_allocator_bakeoff/vustx_daily.parquet", filters=filters)
    industries.index = pd.DatetimeIndex(industries.index, name="date")
    factors.index = pd.DatetimeIndex(factors.index, name="date")
    vustx["date"] = pd.to_datetime(vustx.date); vustx = vustx.set_index("date")
    common = industries.index.intersection(factors.index).intersection(vustx.index)
    returns = industries.loc[common, list(SLEEVES[:-1])].join(
        vustx.loc[common, ["vustx_total_return"]].rename(columns={"vustx_total_return": "VUSTX"}))
    rf = factors.loc[common, "risk_free_return"]
    if common.max() > HARD_MAX or returns.isna().any().any():
        raise ValueError("return-panel hard guard failed")
    positions = pd.Series(np.arange(len(common)), index=common)
    executions = pd.DatetimeIndex(signal.execution_date)
    starts = positions.loc[executions].to_numpy(int)
    ends = np.r_[starts[1:], len(common)].astype(int)
    train_ids = np.flatnonzero(executions <= TRAIN_END)
    validation_ids = np.flatnonzero(executions >= pd.Timestamp("2014-01-01"))
    if train_ids[-1] + 1 >= len(signal) or signal.signal_date.iloc[train_ids[-1]] > TRAIN_END:
        raise ValueError("training next-observation boundary invalid")
    panel = {
        "dates": common, "returns": returns.to_numpy(np.float64), "rf": rf.to_numpy(np.float64),
        "signals": idx, "executions": executions, "starts": starts, "ends": ends,
        "B": B, "F": F, "z": z, "z_raw": z_raw,
        "train_ids": train_ids, "validation_ids": validation_ids,
        "sleeves": list(SLEEVES), "obs_dim": int(registry["observation"]["dimension"]),
        "action_dim": 14, "registry": registry,
    }
    h = hashlib.sha256()
    for key in ("returns", "rf", "starts", "ends", "B", "F", "z"):
        h.update(np.ascontiguousarray(panel[key]).tobytes())
    panel["signature"] = h.hexdigest()
    return panel


def action_to_effective(action) -> np.ndarray:
    action = np.asarray(action, float).reshape(-1)
    if len(action) != 14 or not np.isfinite(action).all():
        raise ValueError("action must contain 14 finite values")
    composition = np.clip(action[:13], 0, None)
    composition = composition / composition.sum() if composition.sum() > 1e-12 else np.full(13, 1 / 13)
    exposure = float(np.clip(action[13], 0, 1))
    effective = np.r_[composition * exposure, 1 - exposure]
    return effective / effective.sum()


def effective_to_action(effective) -> np.ndarray:
    w = np.clip(np.asarray(effective, float).reshape(-1), 0, None)
    if len(w) != 14 or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("effective weights must be a feasible 14-vector")
    w /= w.sum(); exposure = float(w[:13].sum())
    composition = w[:13] / exposure if exposure > 1e-12 else np.full(13, 1 / 13)
    return np.r_[composition, exposure]


def ensemble_actions(actions: list[np.ndarray]) -> np.ndarray:
    return effective_to_action(np.mean([action_to_effective(a) for a in actions], axis=0))


def reward_components(net, gross, rf, cost, reward_spec: dict) -> dict:
    net = np.asarray(net, float); gross = np.asarray(gross, float); rf = np.asarray(rf, float)
    if np.any(~np.isfinite(net)) or np.any(1 + net <= 0):
        raise ValueError("invalid log1p reward input")
    log_growth = float(np.log1p(net).sum())
    quadratic = float(0.5 * reward_spec["risk_lambda"] * np.square(net).sum())
    losses = -(net - rf)
    tail_excess = float(np.maximum(0, losses - reward_spec["tail_threshold"]).sum())
    unscaled = {"current": log_growth - quadratic, "log": log_growth,
                "tail": log_growth - reward_spec["tail_lambda"] * tail_excess}[reward_spec["kind"]]
    return {"reward": float(reward_spec["scale"] * unscaled), "gross_simple_sum": float(gross.sum()),
            "net_simple_sum": float(net.sum()), "transaction_cost": float(cost),
            "log_growth": log_growth, "quadratic_penalty": quadratic,
            "tail_excess_loss": tail_excess,
            "scaled_tail_penalty": float(reward_spec["scale"] * reward_spec["tail_lambda"] * tail_excess)}


def named_stream_seeds(seed: int) -> dict:
    names = ("model_initialization", "exploration", "replay_sampling", "episode_dates", "starting_holdings")
    ss = np.random.SeedSequence([20260905, int(seed)])
    return {name: int(child.generate_state(1, dtype=np.uint32)[0]) for name, child in zip(names, ss.spawn(len(names)))}


def bellman_target_numpy(reward, terminated, next_soft_value, gamma=1.0):
    """Reference target: truncation is intentionally absent from the bootstrap mask."""
    r = np.asarray(reward, float)
    terminal = np.asarray(terminated, float)
    return r + float(gamma) * (1.0 - terminal) * np.asarray(next_soft_value, float)


class BakeoffEnv:
    """Continuing weekly portfolio environment with artificial boundaries as truncations."""
    def __init__(self, panel: dict, config_id: str, treatment: str, seed: int,
                 partition="training", episode_decisions=52):
        if config_id not in CONFIGS or treatment not in ARMS:
            raise ValueError("unknown configuration or treatment")
        self.panel, self.config_id, self.treatment = panel, config_id, treatment
        self.registry = panel["registry"]; self.partition = partition
        self.episode_decisions = int(episode_decisions)
        streams = named_stream_seeds(seed)
        self.date_rng = np.random.default_rng(streams["episode_dates"])
        self.holdings_rng = np.random.default_rng(streams["starting_holdings"])
        self.ids = np.asarray(panel["train_ids"] if partition == "training" else panel["validation_ids"], int)
        self.reward_spec = self.registry["configurations"][config_id]["reward"]
        self.use_features = bool(self.registry["configurations"][config_id]["compact_features"])
        self.ptr = self.offset = self.steps = 0
        self.composition = np.full(13, 1 / 13); self.exposure = 0.0

    def _obs(self, absolute_row: int) -> np.ndarray:
        z = self.panel["z"][absolute_row] if self.treatment == "R1" else np.zeros(1, np.float32)
        features = self.panel["F"][absolute_row] if self.use_features else np.zeros(self.panel["F"].shape[1], np.float32)
        obs = np.concatenate([self.panel["B"][absolute_row], features, z,
                              self.composition.astype(np.float32), np.array([self.exposure], np.float32)]).astype(np.float32)
        if obs.shape != (self.panel["obs_dim"],) or not np.isfinite(obs).all():
            raise AssertionError("observation contract failed")
        return obs

    def reset(self, start=None, validation_cash=True):
        self.steps = 0
        if self.partition == "training":
            maximum = len(self.ids) - self.episode_decisions - 1
            if maximum < 0:
                raise ValueError("not enough training rows for valid truncation next observation")
            self.offset = int(self.date_rng.integers(0, maximum + 1)) if start is None else int(start)
            self.exposure = float(self.holdings_rng.uniform(0, 1))
            self.composition = self.holdings_rng.dirichlet(np.ones(13))
        else:
            self.offset = 0 if start is None else int(start)
            if validation_cash:
                self.exposure = 0.0; self.composition = np.full(13, 1 / 13)
        self.ptr = 0
        return self._obs(self.ids[self.offset])

    def step(self, action):
        target = effective_to_action(action_to_effective(action))
        composition, exposure = target[:13], float(target[13])
        row = int(self.ids[self.offset + self.ptr])
        start, end = int(self.panel["starts"][row]), int(self.panel["ends"][row])
        gross = exposure * (self.panel["returns"][start:end] @ composition) + (1 - exposure) * self.panel["rf"][start:end]
        prior_risky = self.exposure * self.composition
        target_risky = exposure * composition
        turnover = float(np.abs(target_risky - prior_risky).sum())
        cost = float(self.registry["transaction_cost_rate"] * turnover)
        net = gross.copy()
        if len(net):
            net[0] -= cost
        terminated = bool(len(net) == 0 or np.any(1 + net <= 0))
        components = reward_components(net, gross, self.panel["rf"][start:end], cost, self.reward_spec) if not terminated else None
        self.composition, self.exposure = composition, exposure
        self.ptr += 1; self.steps += 1
        has_next = self.offset + self.ptr < len(self.ids)
        if not has_next:
            terminated = True
        truncated = bool(not terminated and self.partition == "training" and self.steps >= self.episode_decisions)
        next_obs = self._obs(int(self.ids[self.offset + self.ptr])) if has_next and not terminated else np.zeros(self.panel["obs_dim"], np.float32)
        info = {"row": row, "start": start, "end": end, "turnover": turnover, "cost": cost,
                "gross_returns": gross, "net_returns": net, "effective_weights": action_to_effective(target),
                "reward_components": components, "formation_cost_charged": False}
        return next_obs, (components["reward"] if components else -1e6), terminated, truncated, info
