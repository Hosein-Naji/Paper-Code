"""SAC for four_cell_v2: direct simplex + exposure, gamma = 1.0, truncation-safe.

The critic target is episodic. On decisions 1-51 it is
`r + gamma * (min_q' - alpha * logp')`; on decision 52 it is exactly `r`.
The boundary is an algorithmic finite-horizon terminal, not a market event.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .four_cell_v2_actor import DirectSimplexExposureActor, DirectQNetwork


ALPHA_MIN = 1e-8
ALPHA_MAX = 1.0


def uniform_entropy_upper_bound(sleeves: int = 12) -> float:
    """Maximum entropy on Delta^(sleeves-1) x [0,1] in ALR action coordinates."""
    if int(sleeves) < 2:
        raise ValueError("at least two sleeves are required")
    # The simplex volume is 1/(sleeves-1)! and the unit interval has volume one.
    return -float(math.lgamma(int(sleeves)))


def compose_bellman_target(reward, done, continuing_soft_value, gamma=1.0):
    """Compose exact episodic targets from a precomputed continuing-state soft value."""
    target = reward.clone()
    continuing = done < 0.5
    target[continuing] = reward[continuing] + float(gamma) * continuing_soft_value[continuing]
    return target


@dataclass
class SACConfig:
    obs_dim: int = 36
    sleeves: int = 12
    hidden: tuple = (128, 128)
    gamma: float = 1.0                 # episodic log wealth; NOT the 0.99 default
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    # Temperature moves one order of magnitude more slowly than actor/critics.
    # At 3e-4, a sustained entropy error drives log(alpha) from log(.001) to
    # the fail-closed upper clamp before the policy covariance can respond.
    alpha_lr: float = 3e-5
    alpha_mode: str = "auto"           # "auto" or "fixed"
    init_alpha: float = 0.001
    target_entropy: float = -20.0
    alpha_min: float = ALPHA_MIN
    alpha_max: float = ALPHA_MAX
    batch_size: int = 256
    buffer_capacity: int = 105_000
    learning_starts: int = 5_000
    updates_per_env_step: int = 1
    max_gradient_steps: int = 100_000
    validation_interval: int = 10_000
    early_stop_from: int = 60_000
    patience: int = 3
    seed: int = 1

    def __post_init__(self):
        if self.alpha_mode not in ("auto", "fixed"):
            raise ValueError("alpha_mode must be 'auto' or 'fixed'")
        if self.target_entropy is None or not np.isfinite(self.target_entropy):
            raise ValueError("four_cell_v2 requires a finite frozen target entropy")
        upper = uniform_entropy_upper_bound(self.sleeves)
        if float(self.target_entropy) > upper + 1e-12:
            raise ValueError(
                f"target entropy {self.target_entropy} exceeds the uniform-entropy upper "
                f"bound {upper:.12f} for Delta^{self.sleeves - 1} x [0,1]")
        if self.gamma != 1.0:
            raise ValueError("four_cell_v2 freezes gamma = 1.0; change it only by work order")
        if not (0 < self.alpha_min < self.init_alpha < self.alpha_max):
            raise ValueError("initial alpha must lie strictly inside its positive clamps")
        if self.updates_per_env_step != 1:
            raise ValueError("four_cell_v2 freezes one update per environment step")
        required_transitions = self.learning_starts + self.max_gradient_steps - 1
        if self.buffer_capacity < required_transitions:
            raise ValueError(
                f"replay capacity {self.buffer_capacity} would wrap before the maximum-budget "
                f"{required_transitions} transitions")


class ReplayBuffer:
    """Core buffer only. No zlev/ulev/bt/bt2/Lexec: the residual-baseline action is gone."""

    def __init__(self, capacity, obs_dim, act_dim):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.act = np.zeros((self.capacity, act_dim), np.float32)
        self.rew = np.zeros((self.capacity, 1), np.float32)
        self.obs2 = np.zeros((self.capacity, obs_dim), np.float32)
        self.done = np.zeros((self.capacity, 1), np.float32)
        self.trunc = np.zeros((self.capacity, 1), np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, o2, done, truncated):
        if done and truncated:
            raise AssertionError("a transition cannot be both terminal and truncated")
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = o, a, r
        self.obs2[i], self.done[i], self.trunc[i] = o2, float(done), float(truncated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, device):
        idx = np.random.randint(0, self.size, size=batch)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.obs), t(self.act), t(self.rew), t(self.obs2), t(self.done)

    def counts(self):
        return {"size": int(self.size), "n_done": int(self.done[:self.size].sum()),
                "n_truncated": int(self.trunc[:self.size].sum())}


class FourCellV2SAC:
    def __init__(self, cfg: SACConfig, device=None):
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        act_dim = cfg.sleeves + 1
        self.actor = DirectSimplexExposureActor(cfg.obs_dim, cfg.sleeves, cfg.hidden).to(self.device)
        self.q1 = DirectQNetwork(cfg.obs_dim, act_dim, cfg.hidden).to(self.device)
        self.q2 = DirectQNetwork(cfg.obs_dim, act_dim, cfg.hidden).to(self.device)
        self.t1 = copy.deepcopy(self.q1)
        self.t2 = copy.deepcopy(self.q2)
        for p in list(self.t1.parameters()) + list(self.t2.parameters()):
            p.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.critic_lr)
        self.log_alpha = torch.tensor(float(np.log(cfg.init_alpha)), requires_grad=True,
                                      device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)
        self.buffer = ReplayBuffer(cfg.buffer_capacity, cfg.obs_dim, act_dim)
        self.gradient_steps = 0

    @property
    def alpha(self):
        if self.cfg.alpha_mode == "fixed":
            return torch.tensor(self.cfg.init_alpha, device=self.device)
        return self.log_alpha.exp().detach()

    def load_actor(self, state_dict):
        self.actor.load_state_dict(state_dict)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(np.asarray(obs, np.float32), device=self.device).unsqueeze(0)
        a, _, _ = self.actor.sample(o, deterministic=deterministic)
        return a.squeeze(0).cpu().numpy()

    def update(self):
        cfg = self.cfg
        o, a, r, o2, d = self.buffer.sample(cfg.batch_size, self.device)
        alpha = self.alpha
        with torch.no_grad():
            # Do not even evaluate a next action/Q/log-density for terminal rows. Their target is
            # assigned directly from the observed reward and is therefore bit-exact.
            bootstrap = torch.zeros_like(r)
            continuing = d[:, 0] < 0.5
            if torch.any(continuing):
                a2, _, lp2 = self.actor.sample(o2[continuing])
                target_q = (torch.min(self.t1(o2[continuing], a2),
                                      self.t2(o2[continuing], a2)) - alpha * lp2)
                bootstrap[continuing] = target_q
            y = compose_bellman_target(r, d, bootstrap, cfg.gamma)
        if not torch.isfinite(y).all():
            raise FloatingPointError("non-finite critic target")
        loss_c = nn.functional.mse_loss(self.q1(o, a), y) + nn.functional.mse_loss(self.q2(o, a), y)
        if not torch.isfinite(loss_c):
            raise FloatingPointError("non-finite critic loss")
        self.critic_opt.zero_grad(set_to_none=True)
        loss_c.backward()
        self.critic_opt.step()

        an, _, lp = self.actor.sample(o)
        loss_a = (alpha * lp - torch.min(self.q1(o, an), self.q2(o, an))).mean()
        if not torch.isfinite(loss_a) or not torch.isfinite(lp).all():
            raise FloatingPointError("non-finite actor loss or log density")
        self.actor_opt.zero_grad(set_to_none=True)
        loss_a.backward()
        self.actor_opt.step()

        stats = {"critic_loss": float(loss_c.detach()), "actor_loss": float(loss_a.detach()),
                 "log_prob": float(lp.mean().detach()),
                 "realized_entropy": float((-lp.mean()).detach()),
                 "alpha_before": float(alpha), "critic_target_gamma": float(cfg.gamma)}
        if cfg.alpha_mode == "auto":
            loss_al = -(self.log_alpha * (lp.detach() + cfg.target_entropy)).mean()
            if not torch.isfinite(loss_al):
                raise FloatingPointError("non-finite alpha loss")
            self.alpha_opt.zero_grad(set_to_none=True)
            loss_al.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.clamp_(math.log(cfg.alpha_min), math.log(cfg.alpha_max))
            stats["alpha_loss"] = float(loss_al.detach())
        alpha_after = float(self.alpha)
        stats["alpha"] = alpha_after
        stats["alpha_at_clamp"] = bool(
            alpha_after <= cfg.alpha_min * (1.0 + 1e-7)
            or alpha_after >= cfg.alpha_max * (1.0 - 1e-7))

        with torch.no_grad():
            # Fused Polyak: ~4 kernel launches instead of ~24. At 128/128 these networks are
            # launch-overhead bound, so the per-parameter loop was a measurable cost.
            for src, tgt in ((self.q1, self.t1), (self.q2, self.t2)):
                sp, tp = list(src.parameters()), list(tgt.parameters())
                torch._foreach_mul_(tp, 1 - cfg.tau)
                torch._foreach_add_(tp, sp, alpha=cfg.tau)
        self.gradient_steps += 1
        if not all(np.isfinite(v) for v in stats.values() if not isinstance(v, bool)):
            raise FloatingPointError("non-finite SAC update statistic")
        return stats

    def deterministic_action_fn(self):
        def fn(obs):
            return self.act(obs, deterministic=True)
        return fn


def hyperparameter_table(cfg: SACConfig) -> list[dict]:
    """Every value with a standard / non-standard flag and a one-line justification."""
    return [
        {"parameter": "discount gamma", "value": cfg.gamma, "flag": "NON-STANDARD",
         "justification": "Episodic 52-week log wealth. SAC's usual 0.99 puts 0.59 weight on the "
                          "terminal step and would optimize a different objective. Work-order decision 4."},
        {"parameter": "entropy temperature mode", "value": cfg.alpha_mode, "flag": "NON-STANDARD",
         "justification": "Gen 2 used fixed alpha=0.003 for a 1-D sizing action. The v2 action has "
                          "12 latent coordinates; a temperature calibrated for 1-D under-explores "
                          "badly in 12-D. Auto-tuning is SAC's own default mechanism."},
        {"parameter": "target entropy", "value": cfg.target_entropy, "flag": "NON-STANDARD",
         "justification": "Frozen at -20.0. The uniform-density entropy upper bound on "
                          "Delta^11 x [0,1] is -log(11!) = -17.5023, so -12 is unattainable."},
        {"parameter": "initial alpha", "value": cfg.init_alpha, "flag": "NON-STANDARD",
         "justification": "Frozen Generation-3 starting temperature; auto-tuned thereafter."},
        {"parameter": "alpha clamps", "value": f"[{cfg.alpha_min}, {cfg.alpha_max}]",
         "flag": "standard safety",
         "justification": "Numerical safety bounds; reaching either clamp is a fail-closed condition."},
        {"parameter": "actor learning rate", "value": cfg.actor_lr, "flag": "standard",
         "justification": "SAC reference value. Gen 2 used 1e-4, tuned for a different action space."},
        {"parameter": "critic learning rate", "value": cfg.critic_lr, "flag": "standard",
         "justification": "SAC reference value; same as Gen 2."},
        {"parameter": "alpha learning rate", "value": cfg.alpha_lr, "flag": "AMENDED",
         "justification": "3e-5 prevents the observed 3e-4 log-temperature runaway from "
                          "reaching the fail-closed clamp before policy entropy can respond."},
        {"parameter": "tau (Polyak)", "value": cfg.tau, "flag": "standard",
         "justification": "SAC reference value; same as Gen 2."},
        {"parameter": "batch size", "value": cfg.batch_size, "flag": "standard",
         "justification": "SAC reference value; same as Gen 2."},
        {"parameter": "replay capacity", "value": cfg.buffer_capacity, "flag": "NON-STANDARD",
         "justification": "105,000 exceeds the 104,999 transitions generated by 5,000 learning-"
                          "start transitions plus 100,000 updates, so no transition is evicted."},
        {"parameter": "updates per env step", "value": cfg.updates_per_env_step, "flag": "NON-STANDARD",
         "justification": "1, so the budget in gradient steps equals the budget in environment "
                          "steps. Gen 2 used 4 env steps per update; 1 makes the two budgets the "
                          "same number and removes an ambiguity."},
        {"parameter": "learning starts", "value": cfg.learning_starts, "flag": "standard",
         "justification": "5,000 transitions from the BC-initialized stochastic policy before the first update."},
        {"parameter": "max gradient steps", "value": cfg.max_gradient_steps, "flag": "NON-STANDARD",
         "justification": "Work-order decision 5: Gen 2's budget diagnostic selected step 30,000 "
                          "under 50k/100k/150k caps and both larger caps early-stopped at 90k."},
        {"parameter": "validation interval", "value": cfg.validation_interval, "flag": "standard",
         "justification": "Same as Gen 2."},
        {"parameter": "early stop armed at", "value": cfg.early_stop_from, "flag": "standard",
         "justification": "Same as Gen 2; patience 3 validations, restore best."},
        {"parameter": "episode length", "value": 52, "flag": "NON-STANDARD",
         "justification": "52 weekly decisions define the finite optimization horizon. Decision "
                          "52 is terminal and its target is exactly the observed reward."},
        {"parameter": "networks", "value": str(cfg.hidden), "flag": "standard",
         "justification": "128/128 actor and each critic, per the frozen v2 diagnostic."},
    ]
