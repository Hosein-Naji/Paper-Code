"""Bounded SAC variants; common stochastic action map and target equations."""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
from .common import Config
from experiments.final_pre_campaign_20261027.algorithms import Learner as ParentLearner,Actor,optimize,finite,cpu_tree
from experiments.final_rl_bakeoff.sac_runtime import QNetwork

class SkipActor(Actor):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.regime_skip=nn.Parameter(torch.zeros(()))
    def distribution(self,o):
        mu,ls=super().distribution(o)
        return torch.cat([mu[...,:12],mu[...,12:]+self.regime_skip*o[...,45:46]],-1),ls

class SkipQ(QNetwork):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.regime_skip=nn.Parameter(torch.zeros(()))
    def forward(self,o,a): return super().forward(o,a)+self.regime_skip*o[...,45:46]*a[...,-1:]

class Learner(ParentLearner):
    def __init__(self,seed,c):
        super().__init__(seed,c)
        if c.design in ('D3','D4'):
            for name,cls,args in [('actor',SkipActor,(60,13,c.hidden)),('q1',SkipQ,(60,14,c.hidden)),('q2',SkipQ,(60,14,c.hidden))]:
                with torch.random.fork_rng(devices=[]): obj=cls(*args)
                obj.load_state_dict(getattr(self,name).state_dict(),strict=False);setattr(self,name,obj.to(self.device))
            self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2)
            for net in (self.t1,self.t2):
                for p in net.parameters():p.requires_grad_(False)
            adam=lambda p:torch.optim.Adam(p,lr=c.lr,foreach=False,fused=False)
            self.actor_opt=adam(self.actor.parameters());self.critic_opt=adam(list(self.q1.parameters())+list(self.q2.parameters()))

    def extra_penalty(self,net):
        if self.c.design!='D4': return 0.
        w=net.trunk[0].weight if hasattr(net,'trunk') else net.net[0][0].weight
        # Explicit half-L2 coefficient ONLY on weights from the raw X block;
        # never decay holdings, z, bias, target nets or temperature.
        return .5e-4*w[:,17:34].square().sum()

    def state(self):
        # CPU workers must not create CUDA contexts by querying CUDA RNG state.
        return dict(config=self.c.dictionary(),seed=self.seed,
            networks={n:cpu_tree(getattr(self,n).state_dict()) for n in self.network_names},
            optimizers={n:cpu_tree(getattr(self,n).state_dict()) for n in self.opt_names},
            log_alpha=cpu_tree(self.log_alpha),exploration=self.exploration.get_state().cpu(),smoothing=self.smoothing.get_state().cpu(),
            minibatches=copy.deepcopy(self.minibatches.bit_generator.state),replay=self.replay.state(),cycles=self.cycles,
            optimizer_steps=self.optimizer_steps,actor_steps=self.actor_steps,last=copy.deepcopy(self.last),
            global_rng=dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if self.device.startswith('cuda') else []))

    def update(self,work):
        c=self.c;diagnostic=self.cycles==0 or (self.cycles+1)%500==0
        o,a,r,nxt,term,trunc,valid=self.replay.sample_device(c.batch_size,self.device)
        with torch.no_grad():
            a2,_,lp2=self.actor.sample(nxt,self.exploration)
            qt=torch.minimum(self.t1(nxt,a2),self.t2(nxt,a2))
            y=r+c.gamma*(1-term)*valid*(qt-self.log_alpha.exp().detach()*lp2)
        qloss=F.mse_loss(self.q1(o,a),y)+F.mse_loss(self.q2(o,a),y)+self.extra_penalty(self.q1)+self.extra_penalty(self.q2)
        cg=optimize(qloss,self.critic_opt,list(self.q1.parameters())+list(self.q2.parameters()),work=work,diagnostic=diagnostic)
        critics=list(self.q1.parameters())+list(self.q2.parameters())
        for p in critics:p.requires_grad_(False)
        try:
            an,_,lp=self.actor.sample(o,self.exploration)
            aloss=(self.log_alpha.exp().detach()*lp-torch.minimum(self.q1(o,an),self.q2(o,an))).mean()+self.extra_penalty(self.actor)
            ag=optimize(aloss,self.actor_opt,self.actor.parameters(),work=work,diagnostic=diagnostic)
        finally:
            for p in critics:p.requires_grad_(True)
        tloss=-(self.log_alpha*(lp.detach()-20.)).mean()
        optimize(tloss,self.alpha_opt,[self.log_alpha],work=work,diagnostic=diagnostic)
        with torch.no_grad():
            self.log_alpha.clamp_(math.log(1e-8),0.)
            for source,target in ((self.q1,self.t1),(self.q2,self.t2)):
                for p,t in zip(source.parameters(),target.parameters()):t.mul_(1-c.tau).add_(p,alpha=c.tau)
        finite((p for t in (self.t1,self.t2) for p in t.parameters()),'targets')
        self.cycles+=1;self.actor_steps+=1;self.optimizer_steps+=3
        self.last=dict(cycles=self.cycles,critic_loss=float(qloss.detach()) if diagnostic else None,
            actor_loss=float(aloss.detach()) if diagnostic else None,critic_gradient=cg,actor_gradient=ag,
            alpha=float(self.log_alpha.exp().detach()) if diagnostic else None,
            reward_mean=float(r.mean()) if diagnostic else None,replay_draws=self.replay.draws)
        return self.last
