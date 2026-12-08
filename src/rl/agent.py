"""Extracted from Final_Project_Code.ipynb (REVISION_PLAN.md Phase 6). Do not edit by hand;
edit the notebook or re-run scripts. Behavior-identical to the verified pipeline."""
import os
import numpy as np
import torch
import torch.nn as nn
from ..config import *


def _leverage_squash(z, lev_max=None):
    """tanh-squash to [LEVERAGE_MIN, lev_max] -- CONFIG-DRIVEN (v4 fix: the squash was hardcoded to
    [0,3] while the env clipped at leverage_max=2.0, a dormant action/log-prob mismatch on (2,3];
    both now read the same config bounds). Rev 3.4: lev_max is ARM-SPECIFIC -- default LEVERAGE_MAX
    (=3, frozen FP/Sizer actors, byte-identical) or SLEEVE_LEVERAGE_MAX (=2) for the SleeveActor,
    kept equal to that arm's env clip so no mismatch is reintroduced.

    NOTE: both actors omit the constant log((hi-LEVERAGE_MIN)/2) term of this squash's log-Jacobian.
    It is action-independent, absorbed into the auto-tuned alpha's equilibrium, and identical across
    variants (same arm); being range-independent, the log-prob is unchanged by lev_max."""
    hi = LEVERAGE_MAX if lev_max is None else float(lev_max)
    half = 0.5 * (hi - LEVERAGE_MIN)
    return LEVERAGE_MIN + half * (torch.tanh(z) + 1.0)


def _leverage_warmstart_bias(lev_init, lev_max=None):
    """Inverse of _leverage_squash at the warm-start leverage (clipped strictly inside the range
    so atanh is finite). Rev 3.4: lev_max arm-specific (default LEVERAGE_MAX)."""
    import math
    hi = LEVERAGE_MAX if lev_max is None else float(lev_max)
    lev = float(np.clip(lev_init, LEVERAGE_MIN + 0.05, hi - 0.05))
    u = 2.0 * (lev - LEVERAGE_MIN) / (hi - LEVERAGE_MIN) - 1.0
    return math.atanh(u)


def _residual_leverage(u, b):
    """Rev 3.6 R4-B piecewise residual sizing map around the frozen baseline b_t (in [0.05, 0.95]):
        L = b + u*(1 - b)   if u >= 0
        L = b * (1 + u)     if u <  0
    with u = tanh(z). L(u=-1)=0, L(u=0)=b (C0 branch seam), L(u=1)=1 -> L in [0, 1] by construction,
    so no leverage clip is needed (the env clip at [0, SLEEVE_LEVERAGE_MAX=1] is then a no-op safety).
    `u` and `b` are torch tensors of matching (broadcastable) shape. Used BOTH by the actor's
    _post_process AND the replay-time L(z,b_t)==stored-L assert -- one formula, no drift."""
    return torch.where(u >= 0, b + u * (1.0 - b), b * (1.0 + u))


class ReplayBuffer:
    """Circular replay buffer using numpy arrays (no pytorch overhead on inserts).
    Rev 3.4 R1: optional per-transition sampling weight (stress-transition oversampling). When
    r1_active is False (default) sample() uses the ORIGINAL uniform randint sampler bit-identically."""
    def __init__(self, obs_dim, act_dim, capacity=200_000):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.obs   = np.zeros((capacity, obs_dim),  dtype=np.float32)
        self.act   = np.zeros((capacity, act_dim),  dtype=np.float32)
        self.rew   = np.zeros((capacity, 1),         dtype=np.float32)
        self.obs2  = np.zeros((capacity, obs_dim),  dtype=np.float32)
        self.done  = np.zeros((capacity, 1),         dtype=np.float32)
        self.weight = np.ones((capacity, 1),         dtype=np.float32)   # R1: sampling weight (1.0 = uniform)
        self.r1_active = False                                          # set by SACAgent when --r1-oversample>1
        # Rev 3.6 R4-B (§2.3): per-transition sizing fields (sleeve arm only; zero for legacy arms).
        # z_lev, u=tanh(z), b_t (baseline at obs), b_t2 (baseline at obs2), executed L. Stored so the
        # target-side Jacobian is correct on RESAMPLE and no replay-time b_t recompute is needed (the
        # observation is clipped, so a recomputed b_t would silently mismatch).
        self.zlev  = np.zeros((capacity, 1), dtype=np.float32)
        self.ulev  = np.zeros((capacity, 1), dtype=np.float32)
        self.bt    = np.zeros((capacity, 1), dtype=np.float32)
        self.bt2   = np.zeros((capacity, 1), dtype=np.float32)
        self.Lexec = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, obs, act, rew, obs2, done, weight=1.0):
        self.obs[self.ptr]  = obs
        self.act[self.ptr]  = act
        self.rew[self.ptr]  = rew
        self.obs2[self.ptr] = obs2
        self.done[self.ptr] = done
        self.weight[self.ptr] = weight
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add_sleeve(self, obs, act, rew, obs2, done, weight, z_lev, u_lev, b_t, b_t2, L_exec):
        """Rev 3.6 R4-B: add() + the five sizing fields written at the SAME slot (capture ptr first)."""
        p = self.ptr
        self.add(obs, act, rew, obs2, done, weight)
        self.zlev[p] = z_lev; self.ulev[p] = u_lev; self.bt[p] = b_t; self.bt2[p] = b_t2; self.Lexec[p] = L_exec

    def sample(self, batch_size, device):
        if self.r1_active:                                             # R1: draw transitions ∝ weight
            w = self.weight[:self.size, 0]
            idx = np.random.choice(self.size, size=batch_size, p=w / w.sum())
        else:                                                          # unchanged uniform sampler (bit-identical)
            idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.obs[idx],  device=device),
            torch.tensor(self.act[idx],  device=device),
            torch.tensor(self.rew[idx],  device=device),
            torch.tensor(self.obs2[idx], device=device),
            torch.tensor(self.done[idx], device=device),
        )

    def sample_sleeve(self, batch_size, device):
        """Rev 3.6 R4-B: like sample() but also returns (zlev, ulev, b_t, b_t2, L_exec) for the same
        drawn indices. The index draw uses the SAME sampler as sample(), so a sleeve run's RNG stream is
        preserved; legacy arms call sample() unchanged (byte-identical)."""
        if self.r1_active:
            w = self.weight[:self.size, 0]
            idx = np.random.choice(self.size, size=batch_size, p=w / w.sum())
        else:
            idx = np.random.randint(0, self.size, size=batch_size)
        def _t(a):
            return torch.tensor(a[idx], device=device)
        return (_t(self.obs), _t(self.act), _t(self.rew), _t(self.obs2), _t(self.done),
                _t(self.zlev), _t(self.ulev), _t(self.bt), _t(self.bt2), _t(self.Lexec))

    def get_state(self):
        n = self.size
        return dict(obs=self.obs[:n].copy(), act=self.act[:n].copy(), rew=self.rew[:n].copy(),
                    obs2=self.obs2[:n].copy(), done=self.done[:n].copy(), weight=self.weight[:n].copy(),
                    zlev=self.zlev[:n].copy(), ulev=self.ulev[:n].copy(), bt=self.bt[:n].copy(),
                    bt2=self.bt2[:n].copy(), Lexec=self.Lexec[:n].copy(),
                    ptr=self.ptr, size=self.size, capacity=self.capacity)

    def set_state(self, st):
        n = st['size']
        self.obs[:n] = st['obs']; self.act[:n] = st['act']; self.rew[:n] = st['rew']
        self.obs2[:n] = st['obs2']; self.done[:n] = st['done']
        self.weight[:n] = st.get('weight', np.ones((n, 1), np.float32))   # back-compat: pre-R1 checkpoints
        z0 = np.zeros((n, 1), np.float32)   # back-compat: pre-R4-B checkpoints have no sizing fields
        self.zlev[:n] = st.get('zlev', z0); self.ulev[:n] = st.get('ulev', z0)
        self.bt[:n] = st.get('bt', z0); self.bt2[:n] = st.get('bt2', z0); self.Lexec[:n] = st.get('Lexec', z0)
        self.ptr = st['ptr']; self.size = st['size']


class GaussianActor(nn.Module):
    """
    Outputs a 113-dim action = [direction (112), leverage (1)].

    Design (see handoff doc Section 5 action-space decision): the actor's *stochastic*
    distribution covers two different kinds of outputs that need different treatment
    for a well-defined SAC log-prob:
      - 112 "direction logits": left UNBOUNDED (plain diagonal Gaussian, no squashing).
        A softmax is applied afterwards to get the actual direction vector, but softmax
        is shift-invariant (not invertible), so it is treated as a deterministic head
        OUTSIDE the entropy-regularized latent distribution, which keeps the log-prob
        exact. B1 FIX (revision Phase 3): availability masking + renormalization is now
        done HERE inside _post_process (differentiable), so the executed direction
        equals the action whose density enters the SAC update; the env no longer
        projects the direction post-hoc, and the 0.5 cap is a reward penalty, not a clip.
      - 1 "leverage" dim: bounded to [LEVERAGE_MIN, LEVERAGE_MAX] (config-driven, v4) via the
        standard tanh-squash + Jacobian correction (same formula as the original code already
        had, just isolated to this single dimension).

    The action returned by .sample() / .act() -- [availability-masked softmax(direction),
    scaled-leverage] -- is stored in the replay buffer and conditioned on by the critic,
    AND (times leverage) is what the env executes. The only remaining env-side term is
    the 0.5-cap reward penalty -- see project_weights() docstring.
    """

    def __init__(self, obs_dim, num_assets, log_std_max_score=0.0, log_std_max_lev=0.0,
                 score_temperature=None):
        super().__init__()
        self.num_assets = num_assets
        self.score_temperature = float(score_temperature) if score_temperature is not None \
            else FP_SCORE_TEMPERATURE   # Iter-4: per-run tau_s override (score-damping)
        action_dim = num_assets + 1
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU()
        )
        self.mean_layer = nn.Linear(256, action_dim)
        self.log_std_layer = nn.Linear(256, action_dim)
        self.LOG_STD_MIN = -5.0
        # Iteration-3: PER-HEAD upper cap on log_std. Step-0 forensics showed the SCORE head is
        # pinned at the old global cap (0.0 -> std 1.0) in ~100% of states regardless of alpha,
        # resampling the 112-dim softmax book every day (training turnover 28-32x the eval level).
        # Lowering the score-head cap is the churn lever; the leverage head is capped separately.
        self.log_std_max_score = float(log_std_max_score)
        self.log_std_max_lev = float(log_std_max_lev)
        self.LOG_STD_MAX = self.log_std_max_lev   # back-compat alias (leverage head)

        # Phase 4 warm-start (B2): bias the initial policy toward an invested, ~equal-weight
        # allocation so SGD does not begin in the cash basin. Direction logit biases -> 0 give
        # ~uniform softmax; the leverage bias is set so initial gross leverage ~= LEVERAGE_INIT.
        with torch.no_grad():
            self.mean_layer.bias.zero_()
            self.mean_layer.bias[num_assets] = _leverage_warmstart_bias(LEVERAGE_INIT)
            self.log_std_layer.bias.fill_(ACTOR_LOG_STD_INIT)   # moderate initial exploration

    def forward(self, obs):
        h = self.net(obs)
        mu = self.mean_layer(h)
        raw_ls = self.log_std_layer(h)
        # Iteration-3: per-head upper cap (score dims vs the single leverage dim), shared LOG_STD_MIN
        ls_score = raw_ls[..., :self.num_assets].clamp(self.LOG_STD_MIN, self.log_std_max_score)
        ls_lev = raw_ls[..., self.num_assets:].clamp(self.LOG_STD_MIN, self.log_std_max_lev)
        log_std = torch.cat([ls_score, ls_lev], dim=-1)
        return mu, log_std

    def _availability_from_obs(self, obs):
        # B1 fix: the availability mask is in the observation at block_A slice [4N:5N]
        # (mom21, mom63, vol21, vol63, AVAILABILITY, prev_weights). Masking the direction
        # HERE (differentiably) makes the executed action equal the action whose density
        # enters the SAC update -- project_weights no longer alters direction post-hoc.
        return obs[..., 4 * self.num_assets:5 * self.num_assets]

    def _post_process(self, raw_direction_logits, leverage_unsquashed, availability=None):
        # FP-1: score temperature tau_s (softmax(s/tau_s), DESIGN_FP1.md §0). Config default 1.0
        # reproduces the v3/v4 behavior exactly; the val grid {0.5, 1, 2} is a config knob.
        direction = torch.softmax(raw_direction_logits / self.score_temperature, dim=-1)
        if availability is not None:
            direction = direction * availability
            direction = direction / direction.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        leverage = _leverage_squash(leverage_unsquashed)   # -> [LEVERAGE_MIN, LEVERAGE_MAX] (config)
        return direction, leverage

    def sample(self, obs):
        """Reparameterized sample. Returns (action, raw_z, log_prob)."""
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        z = mu + eps * std  # raw, unsquashed, shape (B, num_assets+1)

        z_dir, z_lev = z[..., :self.num_assets], z[..., self.num_assets:]
        mu_dir, mu_lev = mu[..., :self.num_assets], mu[..., self.num_assets:]
        std_dir, std_lev = std[..., :self.num_assets], std[..., self.num_assets:]
        log_std_dir, log_std_lev = log_std[..., :self.num_assets], log_std[..., self.num_assets:]

        # direction logits: plain Gaussian log-density, NO squashing/Jacobian
        log_prob_dir = (-0.5 * (((z_dir - mu_dir) / (std_dir + 1e-6)) ** 2)
                         - log_std_dir - 0.5 * np.log(2 * np.pi)).sum(dim=-1, keepdim=True)

        # leverage: tanh-squashed Gaussian, WITH Jacobian correction (standard SAC formula)
        log_prob_lev_raw = (-0.5 * (((z_lev - mu_lev) / (std_lev + 1e-6)) ** 2)
                             - log_std_lev - 0.5 * np.log(2 * np.pi)).sum(dim=-1, keepdim=True)
        log_det_jacobian = (2 * (np.log(2) - z_lev - nn.functional.softplus(-2 * z_lev))
                             ).sum(dim=-1, keepdim=True)
        log_prob_lev = log_prob_lev_raw - log_det_jacobian

        log_prob = log_prob_dir + log_prob_lev

        # Numerical safety for high-dimensional SAC log-probs
        log_prob = torch.nan_to_num(log_prob, nan=0.0, posinf=100.0, neginf=-500.0)
        log_prob = torch.clamp(log_prob, min=-500.0, max=100.0)

        availability = self._availability_from_obs(obs)
        direction, leverage = self._post_process(z_dir, z_lev, availability)
        action = torch.cat([direction, leverage], dim=-1)
        return action, z, log_prob

    def act_deterministic(self, obs):
        mu, _ = self.forward(obs)
        mu_dir, mu_lev = mu[..., :self.num_assets], mu[..., self.num_assets:]
        availability = self._availability_from_obs(obs)
        direction, leverage = self._post_process(mu_dir, mu_lev, availability)
        return torch.cat([direction, leverage], dim=-1)

    def log_prob_of_raw(self, obs, z):
        """FP-1/PPO: log-density of a GIVEN raw pre-transform sample z under the current policy
        (same formula as sample(): plain Gaussian for the direction dims, tanh-Jacobian-corrected
        for the leverage dim). PPO stores z at collection time and recomputes this under the
        updated parameters for the clipped importance ratio -- the ratio over z is exact because
        every downstream transform (softmax, masking, squash) is a deterministic function of z."""
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        z_dir, z_lev = z[..., :self.num_assets], z[..., self.num_assets:]
        mu_dir, mu_lev = mu[..., :self.num_assets], mu[..., self.num_assets:]
        std_dir, std_lev = std[..., :self.num_assets], std[..., self.num_assets:]
        log_std_dir, log_std_lev = log_std[..., :self.num_assets], log_std[..., self.num_assets:]
        log_prob_dir = (-0.5 * (((z_dir - mu_dir) / (std_dir + 1e-6)) ** 2)
                         - log_std_dir - 0.5 * np.log(2 * np.pi)).sum(dim=-1, keepdim=True)
        log_prob_lev_raw = (-0.5 * (((z_lev - mu_lev) / (std_lev + 1e-6)) ** 2)
                             - log_std_lev - 0.5 * np.log(2 * np.pi)).sum(dim=-1, keepdim=True)
        log_det_jacobian = (2 * (np.log(2) - z_lev - nn.functional.softplus(-2 * z_lev))
                             ).sum(dim=-1, keepdim=True)
        log_prob = log_prob_dir + log_prob_lev_raw - log_det_jacobian
        log_prob = torch.nan_to_num(log_prob, nan=0.0, posinf=100.0, neginf=-500.0)
        return torch.clamp(log_prob, min=-500.0, max=100.0)


class SleeveActor(nn.Module):
    """DESIGN_V6_SLV1 §5.2: 7-dim action = [6 sleeve scores, leverage]. Scores -> softmax(s/tau_s)
    = sleeve weights (6-simplex); leverage -> tanh-squash to [LEVERAGE_MIN, LEVERAGE_MAX]. Like
    GaussianActor but 6 scores and NO per-asset availability masking (the env handles availability
    within each sleeve). Score head treated as a deterministic softmax OUTSIDE the entropy latent
    (softmax shift-invariant, exact log-prob); leverage head is the standard tanh-Jacobian SAC dim."""

    def __init__(self, obs_dim, num_sleeves=6, log_std_max_score=0.0, log_std_max_lev=0.0,
                 score_temperature=None, hidden_dims=(512, 256)):
        super().__init__()
        self.num_sleeves = num_sleeves
        self.num_assets = num_sleeves   # alias: score-head split count for the shared train_step instrumentation
        self.score_temperature = float(score_temperature) if score_temperature is not None else FP_SCORE_TEMPERATURE
        action_dim = num_sleeves + 1
        hidden_dims = tuple(int(x) for x in hidden_dims)
        assert len(hidden_dims) == 2 and all(x > 0 for x in hidden_dims)
        self.hidden_dims = hidden_dims
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden_dims[0]), nn.ReLU(),
                                 nn.Linear(hidden_dims[0], hidden_dims[1]), nn.ReLU())
        self.mean_layer = nn.Linear(hidden_dims[1], action_dim)
        self.log_std_layer = nn.Linear(hidden_dims[1], action_dim)
        self.LOG_STD_MIN = -5.0
        self.log_std_max_score = float(log_std_max_score)
        self.log_std_max_lev = float(log_std_max_lev)
        self.LOG_STD_MAX = self.log_std_max_lev
        self.lev_max = SLEEVE_LEVERAGE_MAX   # Rev 3.6: env-clip reference only (the R4-B residual map bounds L to [0,1])
        with torch.no_grad():
            self.mean_layer.bias.zero_()                       # uniform sleeve softmax warm start
            # Rev 3.6 R4-B: leverage bias 0 -> u=tanh(0)=0 -> L=b_t (the frozen baseline) as the warm start.
            # (The old [0,lev_max] tanh warm-start is invalid under the residual map; BC re-gen is WO-5.)
            self.mean_layer.bias[num_sleeves] = 0.0
            self.log_std_layer.bias.fill_(ACTOR_LOG_STD_INIT)

    def forward(self, obs):
        h = self.net(obs)
        mu = self.mean_layer(h)
        raw_ls = self.log_std_layer(h)
        ls_score = raw_ls[..., :self.num_sleeves].clamp(self.LOG_STD_MIN, self.log_std_max_score)
        ls_lev = raw_ls[..., self.num_sleeves:].clamp(self.LOG_STD_MIN, self.log_std_max_lev)
        return mu, torch.cat([ls_score, ls_lev], dim=-1)

    def _post_process(self, raw_scores, lev_unsquashed, b_t):
        """Rev 3.6 R4-B: w = softmax(scores/tau); leverage = residual map around b_t. b_t is a
        tensor broadcastable to lev_unsquashed ([..., 1]). Score head untouched."""
        w = torch.softmax(raw_scores / self.score_temperature, dim=-1)
        leverage = _residual_leverage(torch.tanh(lev_unsquashed), b_t)
        return w, leverage

    def _split(self, x):
        return x[..., :self.num_sleeves], x[..., self.num_sleeves:]

    def _logp(self, z, mu, std, log_std, b_t):
        z_s, z_l = self._split(z); mu_s, mu_l = self._split(mu)
        std_s, std_l = self._split(std); ls_s, ls_l = self._split(log_std)
        lp_s = (-0.5 * (((z_s - mu_s) / (std_s + 1e-6)) ** 2) - ls_s - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        lp_l_raw = (-0.5 * (((z_l - mu_l) / (std_l + 1e-6)) ** 2) - ls_l - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        # Rev 3.6 R4-B log|dL/dz| = log s(u) + log(1 - u^2). The stable log(1-u^2) identity
        # (2*(log2 - z - softplus(-2z))) is used -- NEVER form 1-u^2 directly. The state-dependent
        # log s(u) term (s = 1-b if u>=0 else b) is REQUIRED; omitting it is the documented silent
        # failure (A-14 test 15). b_t in [0.05,0.95] -> s in [0.05,0.95] -> log s finite.
        u_l = torch.tanh(z_l)
        log_1mu2 = 2 * (np.log(2) - z_l - nn.functional.softplus(-2 * z_l))
        log_s = torch.log(torch.where(u_l >= 0, 1.0 - b_t, b_t).clamp_min(1e-12))
        ldj = (log_s + log_1mu2).sum(-1, keepdim=True)
        lp = lp_s + lp_l_raw - ldj
        lp = torch.nan_to_num(lp, nan=0.0, posinf=100.0, neginf=-500.0)
        return torch.clamp(lp, min=-500.0, max=100.0)

    def sample(self, obs, b_t):
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        z = mu + torch.randn_like(mu) * std
        log_prob = self._logp(z, mu, std, log_std, b_t)
        z_s, z_l = self._split(z)
        w, leverage = self._post_process(z_s, z_l, b_t)
        return torch.cat([w, leverage], dim=-1), z, log_prob

    def act_deterministic(self, obs, b_t):
        mu, _ = self.forward(obs)
        mu_s, mu_l = self._split(mu)
        w, leverage = self._post_process(mu_s, mu_l, b_t)
        return torch.cat([w, leverage], dim=-1)

    def log_prob_of_raw(self, obs, z, b_t):
        mu, log_std = self.forward(obs)
        return self._logp(z, mu, log_std.exp(), log_std, b_t)


class SizerActor(nn.Module):
    """
    v4 sizer arm (DESIGN_v4.md): 1-dim action = gross leverage on the fixed EW book.
    This is exactly the leverage path of GaussianActor isolated: a tanh-squashed Gaussian
    with the standard SAC Jacobian correction, warm-started at LEVERAGE_INIT. No direction
    head, no availability masking (the book handles availability inside the env).
    """

    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU()
        )
        self.mean_layer = nn.Linear(256, 1)
        self.log_std_layer = nn.Linear(256, 1)
        self.LOG_STD_MIN = -5.0
        self.LOG_STD_MAX = 0.0

        with torch.no_grad():
            self.mean_layer.bias.fill_(_leverage_warmstart_bias(LEVERAGE_INIT))
            self.log_std_layer.bias.fill_(ACTOR_LOG_STD_INIT)

    def forward(self, obs):
        h = self.net(obs)
        mu = self.mean_layer(h)
        log_std = self.log_std_layer(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mu, log_std

    def sample(self, obs):
        """Reparameterized sample. Returns (action, raw_z, log_prob) -- same interface as GaussianActor."""
        mu, log_std = self.forward(obs)
        std = log_std.exp()
        eps = torch.randn_like(mu)
        z = mu + eps * std

        log_prob_raw = (-0.5 * (((z - mu) / (std + 1e-6)) ** 2)
                         - log_std - 0.5 * np.log(2 * np.pi)).sum(dim=-1, keepdim=True)
        log_det_jacobian = (2 * (np.log(2) - z - nn.functional.softplus(-2 * z))
                             ).sum(dim=-1, keepdim=True)
        log_prob = log_prob_raw - log_det_jacobian
        log_prob = torch.nan_to_num(log_prob, nan=0.0, posinf=100.0, neginf=-500.0)
        log_prob = torch.clamp(log_prob, min=-500.0, max=100.0)

        action = _leverage_squash(z)
        return action, z, log_prob

    def act_deterministic(self, obs):
        mu, _ = self.forward(obs)
        return _leverage_squash(mu)


class CriticNet(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dims=(512, 256)):
        super().__init__()
        hidden_dims = tuple(int(x) for x in hidden_dims)
        assert len(hidden_dims) == 2 and all(x > 0 for x in hidden_dims)
        self.hidden_dims = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dims[0]), nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]), nn.ReLU(),
            nn.Linear(hidden_dims[1], 1)
        )

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)


class SACAgent:
    """
    SAC with twin critics (clipped double-Q) and auto-tuned entropy temperature.
    Auto-tuned alpha: log_alpha is a learned parameter with its own optimizer;
    target entropy = -action_dim (standard heuristic, one nat per action dimension).
    """

    def __init__(self, obs_dim, act_dim, device, init_alpha=0.2, alpha_lr=3e-4,
                 gamma=0.99, tau=0.005, actor_lr=1e-4, critic_lr=3e-4,
                 buffer_size=200_000, batch_size=256,
                 train_freq=4, gradient_steps=1, learning_starts=10_000,
                 action_mode='full', alpha_mode='auto', fixed_alpha=0.1, target_entropy=None,
                 log_std_max_score=0.0, log_std_max_lev=0.0, score_temperature=None, r1_oversample=1.0,
                 actor_hidden_dims=(512, 256), critic_hidden_dims=(512, 256)):
        assert action_mode in ('full', 'sizer', 'sleeve')   # v6: sleeve arm (6 scores + leverage)
        assert alpha_mode in ('auto', 'fixed')   # FP-1: fixed-alpha option; Iteration-2: both the
        self.alpha_mode = alpha_mode             # mode and the auto-mode target are configurable
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.learning_starts = learning_starts
        self.act_dim = act_dim
        self.action_mode = action_mode
        self.step_count = 0

        # ---------- networks ----------
        if action_mode == 'sizer':
            assert act_dim == 1, "sizer arm: act_dim must be 1 (leverage only)"
            self.actor = SizerActor(obs_dim).to(device)
        elif action_mode == 'sleeve':
            assert act_dim == 7, "sleeve arm: act_dim must be 7 (6 sleeve scores + leverage)"
            self.actor = SleeveActor(obs_dim, log_std_max_score=log_std_max_score,
                                     log_std_max_lev=log_std_max_lev,
                                     score_temperature=score_temperature,
                                     hidden_dims=actor_hidden_dims).to(device)
        else:
            self.actor = GaussianActor(obs_dim, NUM_ASSETS,
                                       log_std_max_score=log_std_max_score,
                                       log_std_max_lev=log_std_max_lev,
                                       score_temperature=score_temperature).to(device)
        self.critic1 = CriticNet(obs_dim, act_dim, hidden_dims=critic_hidden_dims).to(device)
        self.critic2 = CriticNet(obs_dim, act_dim, hidden_dims=critic_hidden_dims).to(device)
        self.critic1_target = CriticNet(obs_dim, act_dim, hidden_dims=critic_hidden_dims).to(device)
        self.critic2_target = CriticNet(obs_dim, act_dim, hidden_dims=critic_hidden_dims).to(device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        for p in list(self.critic1_target.parameters()) + list(self.critic2_target.parameters()):
            p.requires_grad = False

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=critic_lr)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=critic_lr)

        # ---------- entropy temperature: auto-tuned (Haarnoja 2018) or FIXED (FP-1) ----------
        _a0 = fixed_alpha if alpha_mode == 'fixed' else init_alpha
        self.log_alpha = torch.tensor(np.log(_a0), dtype=torch.float32,
                                       device=device, requires_grad=(alpha_mode == 'auto'))
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr) \
            if alpha_mode == 'auto' else None
        # Iteration-2: explicit target override; default = -dim(A) * scale = -113 for the FP arm
        # (the standard Haarnoja heuristic -- this IS what the code always used, now configurable)
        self.target_entropy = (float(target_entropy) if target_entropy is not None
                               else float(-act_dim) * TARGET_ENTROPY_SCALE)

        self.LOG_ALPHA_MIN = float(np.log(1e-4))
        self.LOG_ALPHA_MAX = float(np.log(1.0))

        # ---------- replay buffer ----------
        self.buffer = ReplayBuffer(obs_dim, act_dim, capacity=buffer_size)
        self.r1_oversample = float(r1_oversample)
        self.buffer.r1_active = self.r1_oversample > 1.0   # Rev 3.4 R1: weighted stress-transition sampling

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_action(self, obs_np, deterministic=False, b_t=None):
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.action_mode == 'sleeve':   # Rev 3.6 R4-B: the leverage residual needs the frozen baseline b_t
            assert b_t is not None, "sleeve arm (R4-B) requires b_t (env.current_bt)"
            bt = torch.as_tensor([[float(b_t)]], dtype=torch.float32, device=self.device)
            action = (self.actor.act_deterministic(obs, bt) if deterministic
                      else self.actor.sample(obs, bt)[0])
            return action.squeeze(0).cpu().numpy()
        # ---- legacy path (FP / sizer): byte-identical to the pre-R4-B code ----
        if deterministic:
            action = self.actor.act_deterministic(obs)
        else:
            action, _, _ = self.actor.sample(obs)
        return action.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def sample_action_sleeve(self, obs_np, b_t):
        """Rev 3.6 R4-B sleeve TRAINING action: stochastic sample at the frozen baseline b_t; returns
        (action_np, z_lev_float) so the loop can store z for the replay-time L(z,b_t)==stored-L assert."""
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        bt = torch.as_tensor([[float(b_t)]], dtype=torch.float32, device=self.device)
        action, z, _ = self.actor.sample(obs, bt)
        z_lev = float(z.squeeze(0)[self.actor.num_sleeves].item())
        return action.squeeze(0).cpu().numpy(), z_lev

    def store_transition(self, obs, act, rew, obs2, done, weight=1.0):
        self.buffer.add(obs, act, float(rew), obs2, float(done), float(weight))

    def store_transition_sleeve(self, obs, act, rew, obs2, done, weight, z_lev, b_t, b_t2):
        """Rev 3.6 R4-B: store the transition plus {z, u, b_t, b_t2, L}. u=tanh(z); L=act's leverage dim."""
        u_lev = float(np.tanh(z_lev)); L_exec = float(act[self.actor.num_sleeves])
        self.buffer.add_sleeve(obs, act, float(rew), obs2, float(done), float(weight),
                               z_lev, u_lev, float(b_t), float(b_t2), L_exec)

    def train_step(self):
        if self.buffer.size < self.learning_starts:
            return None

        self.step_count += 1
        if self.step_count % self.train_freq != 0:
            return None

        losses = {'critic': 0.0, 'actor': 0.0, 'alpha': 0.0, 'alpha_val': 0.0, 'entropy': 0.0,
                  'actor_q_term': 0.0, 'actor_ent_term': 0.0,   # Iteration-2 decomposition
                  'score_logstd_mean': 0.0, 'lev_logstd_mean': 0.0, 'score_capfrac': 0.0}  # Iter-3

        is_sleeve = (self.action_mode == 'sleeve')   # Rev 3.6 R4-B: b_t-aware Jacobian on the sleeve arm only

        for _ in range(self.gradient_steps):
            if is_sleeve:
                obs, act, rew, obs2, done, zlev, ulev, bt, bt2, Lexec = \
                    self.buffer.sample_sleeve(self.batch_size, self.device)
                # §2.3 sample-time assert: L(z, b_t) reproduces the stored executed L (buffer self-consistency;
                # no atanh inversion, no replay-time b_t recompute)
                with torch.no_grad():
                    L_chk = _residual_leverage(torch.tanh(zlev), bt)
                    if not torch.allclose(L_chk, Lexec, atol=1e-5):
                        raise AssertionError(
                            f"R4-B replay: L(z,b_t) != stored L (max|d|={float((L_chk-Lexec).abs().max()):.2e})")
            else:
                obs, act, rew, obs2, done = self.buffer.sample(self.batch_size, self.device)

            # ---- critic targets ----
            with torch.no_grad():
                next_act, _, next_log_prob = (self.actor.sample(obs2, bt2) if is_sleeve
                                              else self.actor.sample(obs2))
                q1_t = self.critic1_target(obs2, next_act)
                q2_t = self.critic2_target(obs2, next_act)
                min_q_t = torch.min(q1_t, q2_t) - self.alpha.detach() * next_log_prob
                y = rew + self.gamma * (1 - done) * min_q_t

            # ---- critic update ----
            q1 = self.critic1(obs, act)
            q2 = self.critic2(obs, act)

            if not torch.isfinite(y).all():
                raise FloatingPointError("Non-finite critic target y detected")

            c_loss = nn.functional.smooth_l1_loss(q1, y) + nn.functional.smooth_l1_loss(q2, y)

            if not torch.isfinite(c_loss):
                print("q1 finite:", torch.isfinite(q1).all().item())
                print("q2 finite:", torch.isfinite(q2).all().item())
                print("y finite:", torch.isfinite(y).all().item())
                print("q1 range:", q1.min().item(), q1.max().item())
                print("q2 range:", q2.min().item(), q2.max().item())
                print("y range:", y.min().item(), y.max().item())
                raise FloatingPointError("Non-finite critic loss detected")
            
            self.critic1_opt.zero_grad(); self.critic2_opt.zero_grad()
            c_loss.backward()
            nn.utils.clip_grad_norm_(self.critic1.parameters(), 1.0)
            nn.utils.clip_grad_norm_(self.critic2.parameters(), 1.0)
            self.critic1_opt.step(); self.critic2_opt.step()

            # ---- actor update (Iteration-2: log the two components separately -- the
            # entropy-over-regularization diagnosis needs |ent_term| vs |q_term| as evidence) ----
            new_act, _, log_prob = (self.actor.sample(obs, bt) if is_sleeve
                                    else self.actor.sample(obs))
            q1_pi = self.critic1(obs, new_act)
            q2_pi = self.critic2(obs, new_act)
            min_q_pi = torch.min(q1_pi, q2_pi)
            ent_term = (self.alpha.detach() * log_prob).mean()   # alpha * log pi  (entropy penalty)
            q_term = min_q_pi.mean()                             # reward-driven term
            a_loss = ent_term - q_term                           # == (alpha*logpi - minQ).mean()
            self.actor_opt.zero_grad()
            a_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()

            # ---- alpha update (skipped entirely in FP-1 fixed-alpha mode) ----
            # Minimize: E[-log_alpha * (log_prob + target_entropy)]
            # When H(pi) < target_entropy -> alpha increases (more exploration);
            # when H(pi) > target_entropy -> alpha decreases (more exploitation).
            if self.alpha_mode == 'auto':
                with torch.no_grad():
                    _, _, log_prob_no_grad = (self.actor.sample(obs, bt) if is_sleeve
                                              else self.actor.sample(obs))
                alpha_loss = -(self.log_alpha * (log_prob_no_grad + self.target_entropy)).mean()
                self.alpha_opt.zero_grad()
                alpha_loss.backward()
                self.alpha_opt.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(self.LOG_ALPHA_MIN, self.LOG_ALPHA_MAX)
            else:
                alpha_loss = torch.tensor(0.0)

            losses['critic'] += c_loss.item()
            losses['actor']  += a_loss.item()
            losses['alpha']  += alpha_loss.item()
            losses['alpha_val'] += self.alpha.item()
            losses['entropy'] += (-log_prob).mean().item()   # policy entropy estimate
            losses['actor_q_term'] += q_term.item()
            losses['actor_ent_term'] += ent_term.item()
            # Iteration-3: per-head log_std + score-head cap-saturation fraction (the churn probe)
            if hasattr(self.actor, 'log_std_max_score'):
                with torch.no_grad():
                    _, ls = self.actor.forward(obs)
                    na = self.actor.num_assets
                    sc, lv = ls[..., :na], ls[..., na:]
                    losses['score_logstd_mean'] += sc.mean().item()
                    losses['lev_logstd_mean'] += lv.mean().item()
                    losses['score_capfrac'] += (sc >= self.actor.log_std_max_score - 0.01).float().mean().item()

        for k in losses:
            losses[k] /= self.gradient_steps
        return losses

    def soft_update_targets(self):
        for p, pt in zip(self.critic1.parameters(), self.critic1_target.parameters()):
            pt.data.mul_(1 - self.tau).add_(self.tau * p.data)
        for p, pt in zip(self.critic2.parameters(), self.critic2_target.parameters()):
            pt.data.mul_(1 - self.tau).add_(self.tau * p.data)

    def save(self, path, global_step=None, save_buffer=True):
        # Phase 4 (4.4): atomic checkpoint with RNG states + replay buffer for exact resume.
        import random
        ckpt = {
            'actor': self.actor.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic1_target': self.critic1_target.state_dict(),
            'critic2_target': self.critic2_target.state_dict(),
            'log_alpha': self.log_alpha.data,
            'actor_opt': self.actor_opt.state_dict(),
            'critic1_opt': self.critic1_opt.state_dict(),
            'critic2_opt': self.critic2_opt.state_dict(),
            'alpha_opt': self.alpha_opt.state_dict() if self.alpha_opt is not None else None,
            'step_count': self.step_count,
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
        os.replace(tmp, path)   # atomic: a completed seed's checkpoint is never half-written

    def load(self, path, restore_training_state=True):
        import random
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ck['actor'])
        self.critic1.load_state_dict(ck['critic1'])
        self.critic2.load_state_dict(ck['critic2'])
        self.critic1_target.load_state_dict(ck['critic1_target'])
        self.critic2_target.load_state_dict(ck['critic2_target'])
        self.log_alpha.data.copy_(ck['log_alpha'])
        self.actor_opt.load_state_dict(ck['actor_opt'])
        self.critic1_opt.load_state_dict(ck['critic1_opt'])
        self.critic2_opt.load_state_dict(ck['critic2_opt'])
        if ck.get('alpha_opt') is not None and self.alpha_opt is not None:
            self.alpha_opt.load_state_dict(ck['alpha_opt'])
        self.step_count = ck['step_count']
        if restore_training_state and ck.get('rng') is not None:
            rng = ck['rng']
            np.random.set_state(rng['numpy']); random.setstate(rng['python'])
            torch.set_rng_state(rng['torch'].cpu() if hasattr(rng['torch'], 'cpu') else rng['torch'])
            if rng.get('torch_cuda') is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rng['torch_cuda']])
        if restore_training_state and ck.get('buffer') is not None:
            self.buffer.set_state(ck['buffer'])
        return int(ck.get('global_step', self.step_count))
