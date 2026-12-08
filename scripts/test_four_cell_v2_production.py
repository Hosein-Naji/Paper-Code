"""Focused atomic-checkpoint and resume tests for the Generation-3 launcher."""
import tempfile
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_four_cell_v2_production import (
    load_loop_checkpoint, save_loop_checkpoint,
)
from src.four_cell_v2_diagnostic import load_diagnostic_config
from src.rl.four_cell_v2_env import FourCellV2Env
from src.rl.four_cell_v2_panel import build_panel
from src.rl.four_cell_v2_sac import FourCellV2SAC, SACConfig


def check(name, condition):
    if not bool(condition):
        raise AssertionError(name)
    print("PASS", name)


def main():
    panel = build_panel(load_diagnostic_config())
    cfg = SACConfig(seed=7, batch_size=2, buffer_capacity=10, learning_starts=2,
                    max_gradient_steps=2, validation_interval=1, early_stop_from=10)
    agent = FourCellV2SAC(cfg, device=torch.device("cpu"))
    env = FourCellV2Env(panel, "R0", seed=7, partition="train")
    obs = env.reset(start=3)
    for _ in range(3):
        action = agent.act(obs)
        nxt, reward, done, truncated, _ = env.step(action)
        agent.buffer.add(obs, action, reward, nxt, done, truncated)
        obs = env.reset() if done or truncated else nxt
        if agent.buffer.size >= cfg.learning_starts:
            agent.update()
    loop = {"sentinel": [1, 2, 3]}
    freeze_sha = "a" * 64
    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "latest_checkpoint.pt"
        save_loop_checkpoint(checkpoint, freeze_sha, "R0", 7, cfg, agent, env, obs, loop)
        check("atomic checkpoint exists without orphan .tmp",
              checkpoint.is_file() and not checkpoint.with_name(checkpoint.name + ".tmp").exists())
        restored_agent = FourCellV2SAC(cfg, device=torch.device("cpu"))
        restored_env = FourCellV2Env(panel, "R0", seed=7, partition="train")
        restored_obs, restored_loop = load_loop_checkpoint(
            checkpoint, freeze_sha, "R0", 7, cfg, restored_agent, restored_env)
        check("resume restores gradient and replay state",
              restored_agent.gradient_steps == agent.gradient_steps
              and restored_agent.buffer.ptr == agent.buffer.ptr
              and restored_agent.buffer.size == agent.buffer.size)
        check("resume restores current observation and environment state",
              np.array_equal(restored_obs, obs)
              and restored_env.ptr == env.ptr and restored_env.offset == env.offset
              and np.array_equal(restored_env.prev_w, env.prev_w))
        check("resume restores loop metadata", restored_loop == loop)
        check("resume restores actor parameters bit-identically",
              all(torch.equal(restored_agent.actor.state_dict()[key], value)
                  for key, value in agent.actor.state_dict().items()))
        try:
            load_loop_checkpoint(checkpoint, "b" * 64, "R0", 7, cfg,
                                 restored_agent, restored_env)
        except ValueError:
            rejected = True
        else:
            rejected = False
        check("resume rejects a different freeze hash", rejected)
    print("ALL GENERATION-3 PRODUCTION CHECKPOINT TESTS PASSED")


if __name__ == "__main__":
    main()
