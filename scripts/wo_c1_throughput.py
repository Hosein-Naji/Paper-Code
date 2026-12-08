"""WORK ORDER ROUND C, item C.1 — gradient-step throughput harness.

Throwaway timing harness. NOT the production environment, NOT the real observation,
NOT the real reward. Random 36-dim observations, the production network shapes, and a
twin-critic SAC update on random replay batches. The only quantity measured is
gradient-step throughput on this hardware for these network shapes.

Usage
-----
    python scripts/wo_c1_throughput.py

Writes C1_throughput.md to the repository root and prints the headline number.
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Project convention (see ~25 existing entry points): OpenMP compatibility flag, then torch
# BEFORE numpy. The reverse order raises OSError [WinError 1114] on c10.dll on this machine.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
import torch.nn as nn

import numpy as np

from src.rl.four_cell_v2_actor import DirectSimplexExposureActor, DirectQNetwork

OBS_DIM = 36
SLEEVES = 12
ACTION_DIM = SLEEVES + 1
HIDDEN = (128, 128)
BATCH = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000, help="total update steps (>=5000 after warm-up)")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="force a device; at 128/128 a laptop GPU is often slower than CPU")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave default)")
    ap.add_argument("--out", default=str(ROOT / "C1_throughput.md"))
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    torch.manual_seed(0)
    np.random.seed(0)

    actor = DirectSimplexExposureActor(OBS_DIM, SLEEVES, HIDDEN).to(device)
    q1 = DirectQNetwork(OBS_DIM, ACTION_DIM, HIDDEN).to(device)
    q2 = DirectQNetwork(OBS_DIM, ACTION_DIM, HIDDEN).to(device)
    t1 = DirectQNetwork(OBS_DIM, ACTION_DIM, HIDDEN).to(device)
    t2 = DirectQNetwork(OBS_DIM, ACTION_DIM, HIDDEN).to(device)
    t1.load_state_dict(q1.state_dict())
    t2.load_state_dict(q2.state_dict())

    a_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    c_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    log_alpha = torch.zeros(1, requires_grad=True, device=device)
    al_opt = torch.optim.Adam([log_alpha], lr=3e-4)
    target_entropy = -float(SLEEVES)

    # Random replay standing in for the real buffer.
    N = 20000
    obs = torch.randn(N, OBS_DIM, device=device)
    obs2 = torch.randn(N, OBS_DIM, device=device)
    rew = torch.randn(N, 1, device=device) * 0.01
    done = torch.zeros(N, 1, device=device)
    with torch.no_grad():
        act, _, _ = actor.sample(obs)
    gamma = 1.0

    def update():
        idx = torch.randint(0, N, (BATCH,), device=device)
        o, o2, r, d, a = obs[idx], obs2[idx], rew[idx], done[idx], act[idx]
        alpha = log_alpha.exp().detach()
        with torch.no_grad():
            a2, _, lp2 = actor.sample(o2)
            tq = torch.min(t1(o2, a2), t2(o2, a2)) - alpha * lp2
            y = r + gamma * (1 - d) * tq
        closs = nn.functional.mse_loss(q1(o, a), y) + nn.functional.mse_loss(q2(o, a), y)
        c_opt.zero_grad(set_to_none=True)
        closs.backward()
        c_opt.step()

        an, _, lp = actor.sample(o)
        aloss = (alpha * lp - torch.min(q1(o, an), q2(o, an))).mean()
        a_opt.zero_grad(set_to_none=True)
        aloss.backward()
        a_opt.step()

        alloss = -(log_alpha.exp() * (lp.detach() + target_entropy)).mean()
        al_opt.zero_grad(set_to_none=True)
        alloss.backward()
        al_opt.step()

        with torch.no_grad():
            for src, tgt in ((q1, t1), (q2, t2)):
                sp, tp = list(src.parameters()), list(tgt.parameters())
                torch._foreach_mul_(tp, 1 - 0.005)
                torch._foreach_add_(tp, sp, alpha=0.005)

    print(f"device={device}  torch={torch.__version__}", flush=True)
    for _ in range(args.warmup):
        update()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    measured = args.steps - args.warmup
    t0 = time.perf_counter()
    for i in range(measured):
        update()
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{measured}", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    per_k = elapsed / measured * 1000.0
    peak_mb = (torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else float("nan")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or "cpu"

    sweep_s = per_k * (2 * 10 * 100_000 / 1000)
    lines = [
        "# C.1 — gradient-step throughput",
        "",
        f"**Seconds per 1,000 gradient steps: {per_k:.4f}**",
        "",
        f"- Device used: `{device}`  ({dev_name})",
        f"- CUDA available: {torch.cuda.is_available()}",
        f"- torch: {torch.__version__}",
        f"- Peak GPU memory: {peak_mb:.1f} MiB" if device.type == "cuda" else "- Peak GPU memory: n/a (CPU run)",
        f"- Measured steps: {measured} after {args.warmup} warm-up steps",
        f"- Elapsed: {elapsed:.2f} s",
        "",
        "## Sizing implication (C.7 ladder)",
        "",
        f"Design target 2 cells x 10 seeds x 100,000 steps = 2,000,000 gradient steps.",
        f"**Projected sweep wall time: {sweep_s/3600:.2f} hours** "
        f"({sweep_s/60:.1f} minutes), excluding environment stepping, BC, and checkpoint overhead.",
        "",
        "| Measured sec/1k | Band |",
        "|---|---|",
        f"| {per_k:.4f} | "
        + ("<= 3 s: run as designed" if per_k <= 3 else
           "3-6 s: run as designed" if per_k <= 6 else
           "6-10 s: drop to 8 seeds, report first" if per_k <= 10 else
           "> 10 s: STOP AND REPORT") + " |",
        "",
        "> This harness measures gradient-step throughput only. The real run adds environment "
        "stepping, periodic validation, and checkpoint I/O. Treat the projection as a lower bound; "
        "C.6 measures the same quantity under the real environment for comparison.",
    ]
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[:12]), flush=True)
    print(f"\nWrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
