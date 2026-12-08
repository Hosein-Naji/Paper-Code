"""FP-1 co-equal optimizer #2: PPO (Schulman et al. 2017) -- DESIGN_FP1.md §6.

Reuses the exact same policy head as SAC (GaussianActor: availability-masked softmax direction
+ tanh-squashed leverage, Phase-3 B1 machinery), so the executed action space is IDENTICAL
across algorithms. The clipped importance ratio is computed over the RAW pre-transform sample z
(GaussianActor.log_prob_of_raw): every downstream transform is a deterministic function of z, so
the ratio over z is the exact policy ratio. Entropy bonus = -E[log pi(z)] (standard practice).

On-policy: no replay buffer. Resume semantics: checkpoints are written at the usual step
intervals; on resume, collection restarts at the saved GLOBAL step with a fresh rollout buffer
(a partial rollout is discarded -- documented, affects at most `horizon` steps of experience).
"""
import os
import numpy as np
import torch
import torch.nn as nn
from ..config import *
from .agent import GaussianActor


class RunningMeanStd:
    """Welford running mean/var (SB3-style return normalizer). Iteration-4."""
    def __init__(self):
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        bmean, bvar, bcount = float(x.mean()), float(x.var()), len(x)
        delta = bmean - self.mean
        tot = self.count + bcount
        self.mean += delta * bcount / tot
        m_a = self.var * self.count
        m_b = bvar * bcount
        M2 = m_a + m_b + delta ** 2 * self.count * bcount / tot
        self.var = M2 / tot
        self.count = tot


class ValueNet(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, obs):
        return self.net(obs)


class PPOAgent:
    """Interface parity with SACAgent where the shared code needs it:
    select_action(obs, deterministic), save/load. Training runs through its own on-policy loop
    (src/rl/train.py::_train_loop_ppo), not the off-policy step loop."""

    def __init__(self, obs_dim, act_dim, device, params=None):
        assert act_dim == NUM_ASSETS + 1, "PPO is implemented for the full-portfolio action space"
        p = dict(PPO_PARAMS)
        if params:
            p.update(params)
        self.p = p
        self.device = device
        self.actor = GaussianActor(obs_dim, NUM_ASSETS).to(device)
        self.value = ValueNet(obs_dim).to(device)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.value.parameters()),
                                    lr=p['lr'])
        self.step_count = 0
        # Iteration-4: running-return normalization so value targets are ~unit-scale despite
        # REWARD_SCALE=100 (audit b). Rewards fed to GAE are divided by the running return std.
        self.normalize_returns = bool(p.get('normalize_returns', True))
        self.ret_rms = RunningMeanStd()
        self.ret_acc = 0.0

    def scale_rewards(self, rewards, dones):
        """Divide rewards by the running std of discounted returns (persistent accumulator across
        rollouts; SB3 VecNormalize-returns). No-op when normalize_returns is False."""
        if not self.normalize_returns:
            return list(rewards)
        returns = []
        for r, d in zip(rewards, dones):
            self.ret_acc = self.ret_acc * self.p['gamma'] + float(r)
            returns.append(self.ret_acc)
            if d:
                self.ret_acc = 0.0
        self.ret_rms.update(returns)
        std = float(np.sqrt(self.ret_rms.var) + 1e-8)
        return [float(r) / std for r in rewards]

    @property
    def alpha(self):
        return torch.tensor(0.0)   # interface parity for the shared logging line

    @torch.no_grad()
    def select_action(self, obs_np, deterministic=False):
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        if deterministic:
            action = self.actor.act_deterministic(obs)
        else:
            action, _, _ = self.actor.sample(obs)
        return action.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def act_rollout(self, obs_np):
        """Sampling step for collection: returns (executed action, raw z, logp, value)."""
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, z, logp = self.actor.sample(obs)
        v = self.value(obs)
        return (action.squeeze(0).cpu().numpy(), z.squeeze(0).cpu().numpy(),
                float(logp.squeeze()), float(v.squeeze()))

    @torch.no_grad()
    def value_of(self, obs_np):
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.value(obs).squeeze())

    def update(self, obs, z, logp_old, adv, ret):
        """One PPO update over a completed rollout (GAE advantages already computed).
        Returns mean losses for instrumentation."""
        p = self.p
        obs = torch.tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        z = torch.tensor(np.asarray(z), dtype=torch.float32, device=self.device)
        logp_old = torch.tensor(np.asarray(logp_old), dtype=torch.float32,
                                device=self.device).unsqueeze(-1)
        adv = torch.tensor(np.asarray(adv), dtype=torch.float32, device=self.device).unsqueeze(-1)
        ret = torch.tensor(np.asarray(ret), dtype=torch.float32, device=self.device).unsqueeze(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = len(obs)
        idx = np.arange(n)
        tot = {'policy': 0.0, 'value': 0.0, 'entropy': 0.0, 'n': 0}
        for _ in range(p['epochs']):
            np.random.shuffle(idx)
            for s in range(0, n, p['minibatch']):
                mb = idx[s:s + p['minibatch']]
                lp = self.actor.log_prob_of_raw(obs[mb], z[mb])
                ratio = torch.exp(torch.clamp(lp - logp_old[mb], -20.0, 20.0))
                surr1 = ratio * adv[mb]
                surr2 = torch.clamp(ratio, 1.0 - p['clip'], 1.0 + p['clip']) * adv[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(self.value(obs[mb]), ret[mb])
                entropy = (-lp).mean()
                loss = (policy_loss + p['value_coef'] * value_loss
                        - p['entropy_coef'] * entropy)
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters())
                                         + list(self.value.parameters()), p['max_grad_norm'])
                self.opt.step()
                tot['policy'] += float(policy_loss)
                tot['value'] += float(value_loss)
                tot['entropy'] += float(entropy)
                tot['n'] += 1
        k = max(tot['n'], 1)
        return {'critic': tot['value'] / k, 'actor': tot['policy'] / k,
                'alpha': 0.0, 'alpha_val': 0.0, 'entropy': tot['entropy'] / k}

    def save(self, path, global_step=None, save_buffer=False):
        import random
        ckpt = {
            'algo': 'ppo',
            'actor': self.actor.state_dict(),
            'value': self.value.state_dict(),
            'opt': self.opt.state_dict(),
            'step_count': self.step_count,
            'global_step': int(global_step) if global_step is not None else self.step_count,
            'rng': {
                'numpy': np.random.get_state(),
                'python': random.getstate(),
                'torch': torch.get_rng_state(),
                'torch_cuda': (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
            },
        }
        tmp = path + '.tmp'
        torch.save(ckpt, tmp)
        os.replace(tmp, path)

    def load(self, path, restore_training_state=True):
        import random
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ck['actor'])
        self.value.load_state_dict(ck['value'])
        self.opt.load_state_dict(ck['opt'])
        self.step_count = ck['step_count']
        if restore_training_state and ck.get('rng') is not None:
            rng = ck['rng']
            np.random.set_state(rng['numpy']); random.setstate(rng['python'])
            torch.set_rng_state(rng['torch'].cpu() if hasattr(rng['torch'], 'cpu') else rng['torch'])
            if rng.get('torch_cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rng['torch_cuda']])
        return int(ck.get('global_step', self.step_count))


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    """Standard GAE(lambda). rewards/values/dones are lists over the rollout; last_value
    bootstraps the final state (0 if the episode terminated there). Returns (adv, returns)."""
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float64)
    gae = 0.0
    for t in reversed(range(T)):
        v_next = last_value if t == T - 1 else values[t + 1]
        nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * v_next * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    returns = adv + np.asarray(values, dtype=np.float64)
    return adv, returns
