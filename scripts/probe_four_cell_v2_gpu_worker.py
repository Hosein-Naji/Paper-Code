"""Non-production deterministic GPU-concurrency probe worker."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import numpy as np

from src.four_cell_v2_diagnostic import load_diagnostic_config
from src.rl.four_cell_v2_env import FourCellV2Env
from src.rl.four_cell_v2_panel import build_panel
from src.rl.four_cell_v2_sac import FourCellV2SAC, SACConfig


def state_hash(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous().numpy()
        digest.update(key.encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", choices=["R0", "R1"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    panel = build_panel(load_diagnostic_config())
    cfg = SACConfig(seed=args.seed, learning_starts=500, max_gradient_steps=500,
                    buffer_capacity=1000, validation_interval=500, early_stop_from=10 ** 9)
    agent = FourCellV2SAC(cfg, device=torch.device("cuda"))
    state = torch.load(ROOT / "outputs/four_cell_v2/stage2/shared_teacher.pt",
                       map_location="cpu", weights_only=True)
    agent.load_actor(state)
    env = FourCellV2Env(panel, args.cell, seed=args.seed, partition="train")
    obs = env.reset()
    last = None
    while agent.gradient_steps < cfg.max_gradient_steps:
        if agent.buffer.size < cfg.learning_starts:
            tensor = torch.as_tensor(obs, device=agent.device).unsqueeze(0)
            action = agent.actor.sample(tensor)[0][0].detach().cpu().numpy()
        else:
            action = agent.act(obs)
        nxt, reward, done, truncated, _ = env.step(action)
        agent.buffer.add(obs, action, reward, nxt, done, truncated)
        obs = env.reset() if done or truncated else nxt
        if agent.buffer.size >= cfg.learning_starts:
            last = agent.update()
    result = {"cell": args.cell, "seed": args.seed,
              "actor_sha256": state_hash(agent.actor.state_dict()),
              "alpha": float(agent.alpha), "last": last}
    Path(args.out).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
