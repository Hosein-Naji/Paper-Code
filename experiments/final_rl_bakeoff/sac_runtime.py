"""User-executed SAC implementation with truncation-safe continuing targets."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


def entropy_upper_bound(sleeves=13):
    return -float(math.lgamma(int(sleeves)))


def mlp(input_dim, hidden):
    layers, last = [], input_dim
    for width in hidden:
        layers += [nn.Linear(last, width), nn.ReLU()]; last = width
    return nn.Sequential(*layers), last


class Actor(nn.Module):
    def __init__(self, obs_dim, sleeves=13, hidden=(128, 128)):
        super().__init__(); self.sleeves = sleeves
        self.trunk, last = mlp(obs_dim, hidden)
        self.mu, self.log_std = nn.Linear(last, sleeves), nn.Linear(last, sleeves)
        corr = torch.full((sleeves - 1, sleeves - 1), .5); corr.fill_diagonal_(1.)
        chol = torch.linalg.cholesky(corr)
        self.register_buffer("alr_chol", chol, persistent=False)
        self.register_buffer("alr_logdet", torch.log(torch.diagonal(chol)).sum(), persistent=False)

    def distribution(self, obs):
        h = self.trunk(obs)
        return self.mu(h), self.log_std(h).clamp(-5, 2)

    def transform(self, z):
        logits = torch.cat([z[..., :self.sleeves - 1], torch.zeros_like(z[..., :1])], -1)
        weights = torch.softmax(logits, -1); exposure = torch.sigmoid(z[..., -1:])
        logdet = torch.log(weights.clamp_min(1e-30)).sum(-1, keepdim=True)
        logdet += torch.log(exposure.clamp_min(1e-30)) + torch.log((1 - exposure).clamp_min(1e-30))
        return torch.cat([weights, exposure], -1), logdet

    def sample(self, obs, generator, deterministic=False):
        mu, log_std = self.distribution(obs); std = log_std.exp()
        eps = torch.zeros_like(mu) if deterministic else torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        scaled = std * eps
        alr = scaled[..., :self.sleeves - 1] @ self.alr_chol.T
        z = mu + torch.cat([alr, scaled[..., -1:]], -1)
        action, logdet = self.transform(z)
        log_raw = (-.5 * (eps.square() + math.log(2 * math.pi))).sum(-1, keepdim=True)
        log_raw -= log_std.sum(-1, keepdim=True) + self.alr_logdet
        return action, z, log_raw - logdet


class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim=14, hidden=(128, 128)):
        super().__init__(); trunk, last = mlp(obs_dim + action_dim, hidden)
        self.net = nn.Sequential(trunk, nn.Linear(last, 1))
    def forward(self, obs, action):
        return self.net(torch.cat([obs, action], -1))


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, action_dim, seed):
        self.obs = np.zeros((capacity, obs_dim), np.float32); self.act = np.zeros((capacity, action_dim), np.float32)
        self.rew = np.zeros((capacity, 1), np.float32); self.obs2 = np.zeros((capacity, obs_dim), np.float32)
        self.terminated = np.zeros((capacity, 1), np.float32); self.truncated = np.zeros((capacity, 1), np.float32)
        self.capacity, self.ptr, self.size = capacity, 0, 0; self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, obs2, terminated, truncated):
        if terminated and truncated:
            raise AssertionError("transition cannot be both terminated and truncated")
        if truncated and (not np.isfinite(obs2).all() or np.count_nonzero(obs2) == 0):
            raise AssertionError("truncation must store a valid next observation")
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.obs2[i] = obs, action, reward, obs2
        self.terminated[i], self.truncated[i] = float(terminated), float(truncated)
        self.ptr = (self.ptr + 1) % self.capacity; self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, device):
        idx = self.rng.integers(0, self.size, size=batch)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.obs), t(self.act), t(self.rew), t(self.obs2), t(self.terminated), t(self.truncated)


@dataclass
class SACSpec:
    obs_dim: int; seed: int; model_seed: int; exploration_seed: int; replay_seed: int
    hidden: tuple = (128, 128); gamma: float = 1.0; tau: float = .005
    actor_lr: float = .0003; critic_lr: float = .0003; alpha_lr: float = .00003
    init_alpha: float = .001; target_entropy: float = -20.; batch_size: int = 256
    replay_capacity: int = 105000; learning_starts: int = 5000; max_gradient_steps: int = 100000

    def __post_init__(self):
        if self.gamma != 1.0 or self.max_gradient_steps != 100000:
            raise ValueError("frozen continuing horizon/budget drift")
        if self.target_entropy > entropy_upper_bound(13) + 1e-12:
            raise ValueError("target entropy exceeds action-support maximum")


class SAC:
    def __init__(self, spec: SACSpec, device=None):
        self.spec = spec; self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.model_seed)
            self.actor = Actor(spec.obs_dim, 13, spec.hidden).to(self.device)
            self.q1 = QNetwork(spec.obs_dim, 14, spec.hidden).to(self.device)
            self.q2 = QNetwork(spec.obs_dim, 14, spec.hidden).to(self.device)
        self.t1, self.t2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for p in list(self.t1.parameters()) + list(self.t2.parameters()): p.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=spec.actor_lr)
        self.critic_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=spec.critic_lr)
        self.log_alpha = torch.tensor(math.log(spec.init_alpha), requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=spec.alpha_lr)
        self.buffer = ReplayBuffer(spec.replay_capacity, spec.obs_dim, 14, spec.replay_seed)
        self.exploration = torch.Generator(device=self.device); self.exploration.manual_seed(spec.exploration_seed)
        self.gradient_steps = 0

    @property
    def alpha(self): return self.log_alpha.exp().detach()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        x = torch.as_tensor(np.asarray(obs, np.float32), device=self.device).unsqueeze(0)
        a, _, _ = self.actor.sample(x, self.exploration, deterministic)
        return a[0].cpu().numpy()

    def update(self):
        o, a, r, o2, terminated, truncated = self.buffer.sample(self.spec.batch_size, self.device)
        alpha = self.alpha
        with torch.no_grad():
            a2, _, lp2 = self.actor.sample(o2, self.exploration)
            soft_next = torch.min(self.t1(o2, a2), self.t2(o2, a2)) - alpha * lp2
            # Only genuine termination suppresses bootstrap; truncated is recorded for audit only.
            y = r + self.spec.gamma * (1 - terminated) * soft_next
        q1, q2 = self.q1(o, a), self.q2(o, a)
        critic_loss = nn.functional.mse_loss(q1, y) + nn.functional.mse_loss(q2, y)
        self.critic_opt.zero_grad(set_to_none=True); critic_loss.backward(); self.critic_opt.step()
        an, _, lp = self.actor.sample(o, self.exploration)
        qn = torch.min(self.q1(o, an), self.q2(o, an)); actor_loss = (alpha * lp - qn).mean()
        self.actor_opt.zero_grad(set_to_none=True); actor_loss.backward(); self.actor_opt.step()
        alpha_loss = -(self.log_alpha * (lp.detach() + self.spec.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True); alpha_loss.backward(); self.alpha_opt.step()
        with torch.no_grad(): self.log_alpha.clamp_(math.log(1e-8), math.log(1.0))
        with torch.no_grad():
            for src, target in ((self.q1, self.t1), (self.q2, self.t2)):
                for p, tp in zip(src.parameters(), target.parameters()): tp.mul_(1 - self.spec.tau).add_(p, alpha=self.spec.tau)
        self.gradient_steps += 1
        return {"critic_loss": float(critic_loss.detach()), "actor_loss": float(actor_loss.detach()),
                "mean_log_probability": float(lp.mean().detach()), "entropy": float(-lp.mean().detach()),
                "alpha": float(self.alpha), "alpha_loss": float(alpha_loss.detach()),
                "mean_q": float(qn.mean().detach()), "mean_target": float(y.mean().detach()),
                "terminated_fraction": float(terminated.mean()), "truncated_fraction": float(truncated.mean())}

