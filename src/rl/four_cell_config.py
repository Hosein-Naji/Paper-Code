"""Loader and fail-closed validation for the isolated four-cell freeze."""
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]
FREEZE_PATH = ROOT / "config" / "four_cell_freeze.yaml"


def load_four_cell_freeze(path=FREEZE_PATH):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["cells"] == ["C0", "C1", "R0", "R1"]
    rl = cfg["rl"]
    tr = cfg["training"]
    assert str(rl["algorithm"]).upper() == "SAC"
    assert list(rl["seeds"]) == list(range(1, 11))
    assert int(rl["observation_dim"]) == 31
    assert int(rl["base_observation_dim"]) == 28
    assert int(rl["posterior_dim"]) == 3
    assert list(rl["actor_hidden"]) == [128, 128]
    assert list(rl["critic_hidden"]) == [128, 128]
    assert tr["replay"]["sampling"] == "uniform"
    assert tr["replay"]["stress_oversampling"] is False
    assert float(tr["replay"]["stress_oversample_weight"]) == 1.0
    assert int(tr["maximum_steps"]) == 100_000
    assert int(tr["validation_interval"]) == 10_000
    assert int(tr["early_stopping"]["earliest_step"]) == 60_000
    assert int(tr["early_stopping"]["patience_validations"]) == 3
    assert cfg["teacher"]["name"] == "C0_VolTarget"
    assert cfg["teacher"]["shared_between"] == ["R0", "R1"]
    assert cfg["conventional"]["C0"] == "VolTarget"
    assert cfg["conventional"]["C1"] == "SoftRegimeVolTarget"
    return cfg


FREEZE = load_four_cell_freeze()


def date_bounds(name):
    block = FREEZE[name]
    return pd.Timestamp(block["start"]), pd.Timestamp(block["end"])


def architecture():
    rl = FREEZE["rl"]
    return tuple(map(int, rl["actor_hidden"])), tuple(map(int, rl["critic_hidden"]))


def economic_signature():
    e = FREEZE["economics"]
    return {
        "reward_type": str(e["reward_type"]),
        "reward_scale": float(e["reward_scale"]),
        "reward_baseline": str(e["reward_baseline"]),
        "transaction_cost_rate": float(e["transaction_cost_rate"]),
        "sleeve_leverage_max": float(e["sleeve_leverage_max"]),
    }
