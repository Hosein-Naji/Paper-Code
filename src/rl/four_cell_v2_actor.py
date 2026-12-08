"""Direct long-only simplex/exposure SAC networks for the v2 diagnostic.

This module is isolated from historical actors. Import requires a working PyTorch
runtime; data/Stage-1 diagnostics deliberately do not import it.
"""
from __future__ import annotations
import copy
import torch
import torch.nn as nn

def mlp(input_dim,hidden_sizes):
    layers=[]; last=input_dim
    for width in hidden_sizes: layers += [nn.Linear(last,width),nn.ReLU()]; last=width
    return nn.Sequential(*layers),last

class DirectSimplexExposureActor(nn.Module):
    def __init__(self,obs_dim,sleeves=12,hidden_sizes=(128,128),log_std_bounds=(-5.,2.)):
        super().__init__(); self.sleeves=sleeves; self.log_std_bounds=log_std_bounds
        self.trunk,last=mlp(obs_dim,hidden_sizes); self.mu=nn.Linear(last,sleeves); self.log_std=nn.Linear(last,sleeves)
        # Symmetric simplex log-ratios are exchangeable with correlation 1/2:
        # Cov(log(w_i/w_K), log(w_j/w_K)) shares the reference-weight term.
        # Keeping this fixed preserves the 12-dimensional reparameterization and
        # deterministic BC action while making the -20 entropy target attainable.
        corr=torch.full((sleeves-1,sleeves-1),.5); corr.fill_diagonal_(1.)
        chol=torch.linalg.cholesky(corr)
        self.register_buffer("_alr_chol",chol,persistent=False)
        self.register_buffer("_alr_logdet",torch.log(torch.diagonal(chol)).sum(),persistent=False)
    def distribution(self,obs):
        h=self.trunk(obs); mu=self.mu(h); lo,hi=self.log_std_bounds
        return mu,torch.clamp(self.log_std(h),lo,hi)
    def transform(self,z):
        logits=torch.cat([z[...,:self.sleeves-1],torch.zeros_like(z[...,:1])],-1)
        weights=torch.softmax(logits,-1); exposure=torch.sigmoid(z[...,-1:])
        logdet=torch.log(weights.clamp_min(1e-30)).sum(-1,keepdim=True)
        logdet+=torch.log(exposure.clamp_min(1e-30))+torch.log((1-exposure).clamp_min(1e-30))
        return torch.cat([weights,exposure],-1),logdet
    def sample(self,obs,deterministic=False):
        mu,log_std=self.distribution(obs); std=log_std.exp()
        eps=torch.zeros_like(mu) if deterministic else torch.randn_like(mu)
        scaled=std*eps
        alr=scaled[...,:self.sleeves-1]@self._alr_chol.T
        noise=torch.cat([alr,scaled[...,-1:]],-1)
        z=mu+noise
        action,logdet=self.transform(z)
        log_raw=(-.5*(eps**2+torch.log(torch.tensor(2*torch.pi,device=z.device)))).sum(-1,keepdim=True)
        log_raw-=log_std.sum(-1,keepdim=True)+self._alr_logdet
        return action,z,log_raw-logdet

class DirectQNetwork(nn.Module):
    def __init__(self,obs_dim,action_dim=13,hidden_sizes=(128,128)):
        super().__init__(); trunk,last=mlp(obs_dim+action_dim,hidden_sizes); self.net=nn.Sequential(trunk,nn.Linear(last,1))
    def forward(self,obs,action): return self.net(torch.cat([obs,action],-1))

def zero_regime_input_weights(actor: DirectSimplexExposureActor,regime_channels=9):
    first=next(m for m in actor.trunk if isinstance(m,nn.Linear))
    with torch.no_grad(): first.weight[:,-regime_channels:]=0
    return actor

def identical_actor_pair_from_teacher(actor: DirectSimplexExposureActor):
    zero_regime_input_weights(actor); r0=copy.deepcopy(actor); r1=copy.deepcopy(actor)
    for a,b in zip(r0.parameters(),r1.parameters()):
        if not torch.equal(a,b): raise AssertionError("teacher actor copies differ")
    return r0,r1

def parameter_counts(obs_dim,hidden_sizes=(128,128),sleeves=12):
    actor=DirectSimplexExposureActor(obs_dim,sleeves,hidden_sizes); critic=DirectQNetwork(obs_dim,sleeves+1,hidden_sizes)
    return {"actor":sum(p.numel() for p in actor.parameters()),"critic_each":sum(p.numel() for p in critic.parameters()),"twin_critics":2*sum(p.numel() for p in critic.parameters())}
