import copy
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

from experiments.final_rl_bakeoff.sac_runtime import Actor as PreviousActor, QNetwork
from experiments.rl_development_20261024.agent import Agent as PreviousAgent, Replay as PreviousReplay, tensor_hash
from experiments.foundation_revision_20261024.learning import bellman_target
from .common import SCHEMA, atomic_replace, object_hash, Interrupted, clean

class Actor(PreviousActor):
    def transform(self, z):
        logits = torch.cat([z[..., :self.sleeves-1], torch.zeros_like(z[..., :1])], -1)
        log_weights = F.log_softmax(logits, dim=-1)
        # Keep the exact old forward action; correct the numerically unstable
        # log-Jacobian through latent log functions, without output-log clamps.
        weights = torch.softmax(logits, dim=-1)
        exposure = torch.sigmoid(z[..., -1:])
        logdet = log_weights.sum(-1, keepdim=True)
        logdet = logdet + F.logsigmoid(z[..., -1:]) + F.logsigmoid(-z[..., -1:])
        return torch.cat([weights, exposure], -1), logdet

class Replay(PreviousReplay):
    def restore(self, state):
        if set(state['arrays']) != set(self.FIELDS):
            raise ValueError('Replay field set mismatch')
        if not isinstance(state['size'], int) or not 0 <= state['size'] <= self.capacity:
            raise ValueError('Replay size invalid')
        if state['capacity'] != self.capacity or not 0 <= state['ptr'] < self.capacity:
            raise ValueError('Replay capacity/pointer invalid')
        if state['size'] < self.capacity and state['ptr'] != state['size']:
            raise ValueError('Partially-filled replay pointer inconsistent')
        for name, value in state['arrays'].items():
            expected = self.arrays[name]
            if value.dtype != expected.dtype or value.shape != (state['size'], expected.shape[1]):
                raise ValueError('Replay array shape/dtype mismatch')
            if not np.isfinite(value).all():
                raise ValueError('Nonfinite replay checkpoint')
        super().restore(state)

class Agent(PreviousAgent):
    def __init__(self, seed, config, actor_state=None):
        super().__init__(seed, config, actor_state)
        old_state = self.actor.state_dict()
        with torch.random.fork_rng(devices=[]):
            self.actor = Actor(60, 13, config.hidden)
        self.actor.load_state_dict(old_state)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.replay = Replay(config.capacity, self.streams[2])
        self.capture_debug = False

    def step_optimizer(self, loss, opt, params, name):
        self.finite(loss, name+' loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            raise FloatingPointError('Missing gradients')
        for g in grads:
            self.finite(g, name+' gradient')
        norm = float(torch.sqrt(sum(g.double().square().sum() for g in grads)))
        opt.step()
        for p in params:
            self.finite(p, name+' parameter')
        for state in opt.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    self.finite(value, name+' optimizer state')
        return norm

    def update(self):
        o, action, raw_reward, nxt, term, trunc, valid = self.replay.sample(self.config.batch_size)
        c = self.config
        reward = raw_reward*c.reward_multiplier
        with torch.no_grad():
            a2, _, lp2 = self.actor.sample(nxt, self.exploration)
            self.finite(lp2, 'next log probability')
            qt = torch.minimum(self.t1(nxt, a2), self.t2(nxt, a2))
            entropy_term = -self.alpha*lp2
            target = bellman_target(reward, qt+entropy_term, term, gamma=c.gamma, bootstrap_valid=valid)
            self.finite(target, 'TD target')
        q1, q2 = self.q1(o, action), self.q2(o, action)
        critic_loss = F.mse_loss(q1, target)+F.mse_loss(q2, target)
        cg = self.step_optimizer(critic_loss, self.critic_opt,
                                 list(self.q1.parameters())+list(self.q2.parameters()), 'critic')
        sampled, _, logp = self.actor.sample(o, self.exploration)
        self.finite(logp, 'actor log probability')
        critics = list(self.q1.parameters())+list(self.q2.parameters())
        for p in critics:
            p.requires_grad_(False)
        try:
            q = torch.minimum(self.q1(o, sampled), self.q2(o, sampled))
            actor_loss = (self.alpha*logp-q).mean()
            ag = self.step_optimizer(actor_loss, self.actor_opt, list(self.actor.parameters()), 'actor')
        finally:
            for p in critics:
                p.requires_grad_(True)
        temperature_loss = -(self.log_alpha*(logp.detach()+c.target_entropy)).mean()
        tg = self.step_optimizer(temperature_loss, self.alpha_opt, [self.log_alpha], 'temperature')
        with torch.no_grad():
            self.log_alpha.clamp_(math.log(1e-8), math.log(1))
            for online, target_net in ((self.q1, self.t1), (self.q2, self.t2)):
                for p, t in zip(online.parameters(), target_net.parameters()):
                    t.mul_(1-c.tau).add_(p, alpha=c.tau)
                    self.finite(t, 'target parameter')
        self.updates += 1
        if self.capture_debug:
            self.last_update_debug = {'TD_targets': target.numpy().copy(), 'next_actions': a2.numpy().copy(),
                                      'actor_actions': sampled.detach().numpy().copy(),
                                      'indices': self.replay.last_indices.copy()}
        return {'update': self.updates, 'critic_loss': float(critic_loss.detach()),
                'actor_loss': float(actor_loss.detach()), 'temperature_loss': float(temperature_loss.detach()),
                'critic_grad_norm': cg, 'actor_grad_norm': ag, 'temperature_grad_norm': tg,
                'alpha': float(self.alpha), 'entropy_sample': float(-logp.detach().mean()),
                'raw_reward_mean': float(raw_reward.mean()), 'reward_abs_mean': float(reward.abs().mean()),
                'TD_target_abs_mean': float(target.abs().mean()), 'Q_abs_mean': float(qt.abs().mean()),
                'entropy_term_abs_mean': float(entropy_term.abs().mean()),
                'entropy_to_reward_abs': float(entropy_term.abs().mean()/(reward.abs().mean()+1e-12)),
                'entropy_to_Q_abs': float(entropy_term.abs().mean()/(qt.abs().mean()+1e-12)),
                'replay_size': self.replay.size, 'replay_draws': self.replay.draws,
                'action_exposure_mean': float(sampled[:, -1].detach().mean()),
                'action_composition_HHI': float(sampled[:, :13].detach().square().sum(1).mean()),
                'truncation_fraction': float(trunc.mean())}

def atomic_torch(path, obj, *, interrupt_before_replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name+'.pending')
    with pending.open('wb') as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if interrupt_before_replace:
        raise Interrupted('Injected atomic checkpoint interruption')
    atomic_replace(pending, path)

def checkpoint(path, identity, agent, env, obs, loop, purpose):
    payload = {'schema': SCHEMA, 'format': 'plain_arrays/v1', 'purpose': purpose,
               'engineering_only': purpose != 'user_calibration', 'identity': identity,
               'identity_hash': object_hash(identity), 'agent': agent.state(),
               'env': env.state(), 'obs': np.asarray(obs).copy(), 'loop': copy.deepcopy(loop)}
    atomic_torch(path, payload)

def load_checkpoint(path, identity, agent, env, purpose):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if (state.get('schema') != SCHEMA or state.get('format') != 'plain_arrays/v1'
            or state.get('identity') != identity or state.get('identity_hash') != object_hash(identity)
            or state.get('purpose') != purpose
            or state.get('engineering_only') != (purpose != 'user_calibration')):
        raise ValueError('Checkpoint identity/purpose mismatch; no migration of WO006 or engineering states')
    agent.restore(state['agent'])
    env.restore(state['env'])
    return state['obs'].copy(), copy.deepcopy(state['loop'])
