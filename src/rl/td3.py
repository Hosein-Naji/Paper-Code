"""FP-1 co-equal optimizer #3: TD3 (Fujimoto et al. 2018) -- DESIGN_FP1.md §6.

Deterministic actor over the SAME transformed action space as SAC/PPO: the actor emits a raw
(113,) vector; the transform (availability-masked softmax(s/tau_s) direction + config-bounded
tanh-squash leverage) is applied AFTER exploration/target-smoothing noise, which lives in the
RAW pre-transform space -- so executed/target actions always satisfy the action-space
constraints by construction, and the critics condition on exactly what the env executes
(B1-consistent). Policy delay, clipped target noise, twin critics per the paper. Buffer excluded
from checkpoints (same sweep discipline as SAC).
"""
import os
import numpy as np
import torch
import torch.nn as nn
from ..config import *
from .agent import ReplayBuffer, CriticNet, GaussianActor, _leverage_squash, _leverage_warmstart_bias


class TD3Actor(nn.Module):
    """Deterministic raw-action actor with the same warm start as GaussianActor (~EW, L~init)."""

    def __init__(self, obs_dim, num_assets):
        super().__init__()
        self.num_assets = num_assets
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, num_assets + 1)
        )
        with torch.no_grad():
            self.net[-1].bias.zero_()
            self.net[-1].bias[num_assets] = _leverage_warmstart_bias(LEVERAGE_INIT)

    def forward(self, obs):
        return self.net(obs)


def transform_raw(raw, obs, num_assets):
    """raw (B, N+1) -> executed action (B, N+1): availability-masked softmax(s/tau_s) direction
    (availability read from the obs slice [4N:5N], the B1 convention shared by every arm)
    + config-bounded tanh-squash leverage. Differentiable (used inside the TD3 actor loss)."""
    raw_dir, raw_lev = raw[..., :num_assets], raw[..., num_assets:]
    direction = torch.softmax(raw_dir / FP_SCORE_TEMPERATURE, dim=-1)
    availability = obs[..., 4 * num_assets:5 * num_assets]
    direction = direction * availability
    direction = direction / direction.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    leverage = _leverage_squash(raw_lev)
    return torch.cat([direction, leverage], dim=-1)


class TD3Agent:
    """Interface parity with SACAgent for the shared off-policy loop:
    select_action / store_transition / train_step / soft_update_targets / save / load."""

    def __init__(self, obs_dim, act_dim, device, params=None):
        assert act_dim == NUM_ASSETS + 1, "TD3 is implemented for the full-portfolio action space"
        p = dict(TD3_PARAMS)
        if params:
            p.update(params)
        self.p = p
        self.device = device
        self.act_dim = act_dim
        self.num_assets = NUM_ASSETS
        self.batch_size = p['batch_size']
        self.learning_starts = p['learning_starts']
        self.gamma = p['gamma']
        self.tau = p['tau']
        self.step_count = 0
        self._critic_updates = 0
        self._last_actor_loss = float('nan')

        self.actor = TD3Actor(obs_dim, NUM_ASSETS).to(device)
        self.actor_target = TD3Actor(obs_dim, NUM_ASSETS).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic1 = CriticNet(obs_dim, act_dim).to(device)
        self.critic2 = CriticNet(obs_dim, act_dim).to(device)
        self.critic1_target = CriticNet(obs_dim, act_dim).to(device)
        self.critic2_target = CriticNet(obs_dim, act_dim).to(device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        for m in (self.actor_target, self.critic1_target, self.critic2_target):
            for q in m.parameters():
                q.requires_grad = False

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=p['actor_lr'])
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=p['critic_lr'])
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=p['critic_lr'])
        self.buffer = ReplayBuffer(obs_dim, act_dim, capacity=p['buffer_size'])

    @property
    def alpha(self):
        return torch.tensor(0.0)   # interface parity for the shared logging line

    @torch.no_grad()
    def select_action(self, obs_np, deterministic=False):
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        raw = self.actor(obs)
        if not deterministic:
            raw = raw + torch.randn_like(raw) * self.p['exploration_noise']
        action = transform_raw(raw, obs, self.num_assets)
        return action.squeeze(0).cpu().numpy()

    def store_transition(self, obs, act, rew, obs2, done):
        self.buffer.add(obs, act, float(rew), obs2, float(done))

    def train_step(self):
        if self.buffer.size < self.learning_starts:
            return None
        self.step_count += 1

        obs, act, rew, obs2, done = self.buffer.sample(self.batch_size, self.device)

        # ---- critic update (target policy smoothing in RAW space, then transform) ----
        with torch.no_grad():
            raw2 = self.actor_target(obs2)
            noise = (torch.randn_like(raw2) * self.p['target_noise']
                     ).clamp(-self.p['noise_clip'], self.p['noise_clip'])
            act2 = transform_raw(raw2 + noise, obs2, self.num_assets)
            q_t = torch.min(self.critic1_target(obs2, act2), self.critic2_target(obs2, act2))
            y = rew + self.gamma * (1 - done) * q_t
        if not torch.isfinite(y).all():
            raise FloatingPointError("TD3: non-finite critic target")
        c_loss = (nn.functional.smooth_l1_loss(self.critic1(obs, act), y)
                  + nn.functional.smooth_l1_loss(self.critic2(obs, act), y))
        self.critic1_opt.zero_grad(); self.critic2_opt.zero_grad()
        c_loss.backward()
        nn.utils.clip_grad_norm_(self.critic1.parameters(), 1.0)
        nn.utils.clip_grad_norm_(self.critic2.parameters(), 1.0)
        self.critic1_opt.step(); self.critic2_opt.step()
        self._critic_updates += 1

        # ---- delayed policy + target updates (Fujimoto 2018) ----
        if self._critic_updates % self.p['policy_delay'] == 0:
            a_pi = transform_raw(self.actor(obs), obs, self.num_assets)
            a_loss = -self.critic1(obs, a_pi).mean()
            self.actor_opt.zero_grad()
            a_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()
            self._last_actor_loss = float(a_loss)
            with torch.no_grad():
                for net, tgt in ((self.actor, self.actor_target),
                                 (self.critic1, self.critic1_target),
                                 (self.critic2, self.critic2_target)):
                    for q, qt in zip(net.parameters(), tgt.parameters()):
                        qt.data.mul_(1 - self.tau).add_(self.tau * q.data)

        return {'critic': float(c_loss), 'actor': self._last_actor_loss,
                'alpha': 0.0, 'alpha_val': 0.0, 'entropy': 0.0}

    def soft_update_targets(self):
        pass   # handled inside train_step at the policy-delay cadence (paper convention)

    def save(self, path, global_step=None, save_buffer=False):
        import random
        ckpt = {
            'algo': 'td3',
            'actor': self.actor.state_dict(), 'actor_target': self.actor_target.state_dict(),
            'critic1': self.critic1.state_dict(), 'critic2': self.critic2.state_dict(),
            'critic1_target': self.critic1_target.state_dict(),
            'critic2_target': self.critic2_target.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
            'critic1_opt': self.critic1_opt.state_dict(),
            'critic2_opt': self.critic2_opt.state_dict(),
            'step_count': self.step_count, 'critic_updates': self._critic_updates,
            'global_step': int(global_step) if global_step is not None else self.step_count,
            'rng': {
                'numpy': np.random.get_state(),
                'python': random.getstate(),
                'torch': torch.get_rng_state(),
                'torch_cuda': (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
            },
        }
        if save_buffer:
            ckpt['buffer'] = self.buffer.get_state()
        tmp = path + '.tmp'
        torch.save(ckpt, tmp)
        os.replace(tmp, path)

    def load(self, path, restore_training_state=True):
        import random
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ck['actor'])
        self.actor_target.load_state_dict(ck['actor_target'])
        self.critic1.load_state_dict(ck['critic1'])
        self.critic2.load_state_dict(ck['critic2'])
        self.critic1_target.load_state_dict(ck['critic1_target'])
        self.critic2_target.load_state_dict(ck['critic2_target'])
        self.actor_opt.load_state_dict(ck['actor_opt'])
        self.critic1_opt.load_state_dict(ck['critic1_opt'])
        self.critic2_opt.load_state_dict(ck['critic2_opt'])
        self.step_count = ck['step_count']
        self._critic_updates = ck.get('critic_updates', self.step_count)
        if restore_training_state and ck.get('rng') is not None:
            rng = ck['rng']
            np.random.set_state(rng['numpy']); random.setstate(rng['python'])
            torch.set_rng_state(rng['torch'].cpu() if hasattr(rng['torch'], 'cpu') else rng['torch'])
            if rng.get('torch_cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rng['torch_cuda']])
        if restore_training_state and ck.get('buffer') is not None:
            self.buffer.set_state(ck['buffer'])
        return int(ck.get('global_step', self.step_count))
