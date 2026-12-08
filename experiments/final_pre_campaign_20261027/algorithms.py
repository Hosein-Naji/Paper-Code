"""Common feasible actions; independent resumable SAC, PPO and TD3 learners."""
import copy
import math
import random
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from experiments.rl_calibration_20261026.agent import Actor as StableActor, Replay as ValidatedReplay
from experiments.rl_development_20261024.agent import neutral
from experiments.final_rl_bakeoff.sac_runtime import QNetwork, mlp
from experiments.foundation_revision_20261024.accounting import action_to_holdings

def backend(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if device.startswith('cuda'):
        if not torch.cuda.is_available() or 'RTX 4050' not in torch.cuda.get_device_name(0):
            raise RuntimeError('Qualified RTX 4050 CUDA backend unavailable; no CPU fallback')
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(.65,0)

def cpu_tree(v):
    if isinstance(v,torch.Tensor):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:cpu_tree(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu_tree(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu_tree(x) for x in v)
    return copy.deepcopy(v)

def global_rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def restore_global(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['cpu'].cpu())
    if r['cuda']:torch.cuda.set_rng_state_all([s.cpu() for s in r['cuda']])

def finite(values,label):
    values=list(values)
    if not values:raise FloatingPointError('Missing '+label)
    # Ordinary non-capturable Adam deliberately keeps step counters on CPU,
    # while moments/parameters live on CUDA. Consolidate within each device.
    for device in {x.device for x in values}:
        if not bool(torch.isfinite(torch.cat([x.reshape(-1) for x in values if x.device==device])).all()):
            raise FloatingPointError('Nonfinite '+label)

def optimize(loss,opt,params,clip=None,work=None,diagnostic=True):
    params=list(params);opt.zero_grad(set_to_none=True);loss.backward()
    grads=[p.grad for p in params if p.grad is not None]
    if not grads:raise FloatingPointError('Missing gradients')
    finite([loss]+grads,'loss/gradients before optimizer')
    norm=torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in grads]).double()) if diagnostic else None
    if clip is not None:nn.utils.clip_grad_norm_(params,clip,error_if_nonfinite=True)
    if work:work.before(optimizers=1)
    opt.step()
    finite(params+[v for s in opt.state.values() for v in s.values() if isinstance(v,torch.Tensor)],'parameters/optimizer')
    return float(norm) if norm is not None else None

class Actor(StableActor):
    def from_shock(self,obs,eps):
        mu,ls=self.distribution(obs)
        scaled=ls.exp()*eps
        z=mu+torch.cat([scaled[...,:12]@self.alr_chol.T,scaled[...,12:]],-1)
        action,ld=self.transform(z)
        lp=(-.5*(eps.square()+math.log(2*math.pi))).sum(-1,keepdim=True)-ls.sum(-1,keepdim=True)-self.alr_logdet-ld
        return action,z,lp
    def log_prob(self,obs,z):
        mu,ls=self.distribution(obs);d=z-mu
        uncorrelated=torch.linalg.solve_triangular(self.alr_chol,d[...,:12].T,upper=False).T
        eps=torch.cat([uncorrelated,d[...,12:]],-1)/ls.exp()
        ld=self.transform(z)[1]
        return (-.5*(eps.square()+math.log(2*math.pi))).sum(-1,keepdim=True)-ls.sum(-1,keepdim=True)-self.alr_logdet-ld

class Replay(ValidatedReplay):
    def sample_device(self,batch,device):
        self.last_indices=self.rng.integers(0,self.size,size=batch);self.draws+=batch
        # One transfer, fixed field/order, same with-replacement sampling law.
        arr=np.concatenate([self.arrays[n][self.last_indices] for n in self.FIELDS],axis=1)
        t=torch.from_numpy(arr).to(device)
        return torch.split(t,[60,14,1,60,1,1,1],dim=1)

class Value(nn.Module):
    def __init__(self):
        super().__init__();trunk,last=mlp(60,(128,128));self.net=nn.Sequential(trunk,nn.Linear(last,1))
    def forward(self,o):return self.net(o)

def gae(rewards,values,next_values,terminated,truncated,gamma=.99,lam=.95):
    """Bootstrap pre-reset observation; never recurse across artificial resets."""
    a=np.zeros(len(rewards),dtype=np.float64);carry=0.
    for i in range(len(a)-1,-1,-1):
        delta=rewards[i]+gamma*(1-float(terminated[i]))*next_values[i]-values[i]
        carry=delta+gamma*lam*(1-float(terminated[i] or truncated[i]))*carry;a[i]=carry
    return a,a+np.asarray(values)

def ppo_terms(logp,old_logp,adv,value,returns):
    ratio=(logp-old_logp).exp();finite([ratio],'PPO ratio')
    policy=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
    vloss=F.mse_loss(value,returns)
    return policy,vloss,ratio

class Learner:
    def __init__(self,seed,c):
        backend(c.device);self.c=c;self.seed=seed;self.device=c.device
        streams=np.random.SeedSequence([20260907,int(seed)]).spawn(8)
        self.streams=[int(s.generate_state(1,dtype=np.uint32)[0]) for s in streams]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.streams[0]);self.actor=Actor(60,13,c.hidden)
            neutral(self.actor)
            if c.algorithm=='PPO':
                self.value=Value()
                with torch.no_grad():self.value.net[0][0].weight[:,17:46]=0
            else:
                self.q1=QNetwork(60,14,c.hidden);self.q2=QNetwork(60,14,c.hidden)
                neutral(self.q1,True);neutral(self.q2,True)
        self.network_names=['actor','value'] if c.algorithm=='PPO' else ['actor','q1','q2']
        if c.algorithm=='TD3':
            for p in self.actor.log_std.parameters():p.requires_grad_(False)
        for name in self.network_names:getattr(self,name).to(self.device)
        if c.algorithm!='PPO':
            for name in ('q1','q2'):
                setattr(self,'t'+name[-1],copy.deepcopy(getattr(self,name)))
            self.network_names+=['t1','t2']
            if c.algorithm=='TD3':self.actor_target=copy.deepcopy(self.actor);self.network_names+=['actor_target']
            for n in self.network_names:
                if n.startswith('t') or n=='actor_target':
                    for p in getattr(self,n).parameters():p.requires_grad_(False)
        adam=lambda ps,lr,wd=0.:torch.optim.Adam(ps,lr=lr,weight_decay=wd,decoupled_weight_decay=False,foreach=False,fused=False)
        if c.algorithm=='PPO':
            self.opt=adam(list(self.actor.parameters())+list(self.value.parameters()),c.lr);self.opt_names=['opt']
        else:
            self.actor_opt=adam((p for p in self.actor.parameters() if p.requires_grad),c.lr,c.weight_decay)
            self.critic_opt=adam(list(self.q1.parameters())+list(self.q2.parameters()),c.lr,c.weight_decay)
            self.opt_names=['actor_opt','critic_opt']
        if c.algorithm=='SAC':
            self.log_alpha=torch.tensor(math.log(.001),device=self.device,requires_grad=True)
            self.alpha_opt=adam([self.log_alpha],.00003);self.opt_names+=['alpha_opt']
        self.exploration=torch.Generator(device=self.device).manual_seed(self.streams[1])
        self.smoothing=torch.Generator(device=self.device).manual_seed(self.streams[5])
        self.minibatches=np.random.default_rng(self.streams[6])
        self.replay=Replay(c.capacity,self.streams[2]) if c.algorithm!='PPO' else None
        self.cycles=0;self.optimizer_steps=0;self.actor_steps=0;self.last={}
    def tensor(self,x):return torch.as_tensor(np.asarray(x,np.float32),device=self.device)
    @torch.no_grad()
    def act(self,obs,deterministic=False,rollout=False):
        o=self.tensor(obs).unsqueeze(0)
        if self.c.algorithm=='TD3':
            mu,_=self.actor.distribution(o)
            z=mu if deterministic else mu+.1*torch.randn(mu.shape,generator=self.exploration,device=self.device)
            a=self.actor.transform(z)[0];lp=None
        else:a,z,lp=self.actor.sample(o,self.exploration,deterministic)
        action=a[0].cpu().numpy();action_to_holdings(action)
        if rollout:return action,z[0].cpu().numpy(),float(lp[0,0]),float(self.value(o)[0,0])
        return action
    def update(self,work):
        c=self.c;td3=c.algorithm=='TD3';delayed=td3 and (self.cycles+1)%2==0
        diagnostic=self.cycles==0 or (self.cycles+1)%500==0
        o,a,r,nxt,term,trunc,valid=self.replay.sample_device(c.batch_size,self.device)
        with torch.no_grad():
            if td3:
                mu,_=self.actor_target.distribution(nxt)
                noise=(.2*torch.randn(mu.shape,generator=self.smoothing,device=self.device)).clamp(-.5,.5)
                a2=self.actor.transform(mu+noise)[0];lp2=torch.zeros_like(r)
            else:a2,_,lp2=self.actor.sample(nxt,self.exploration)
            qt=torch.minimum(self.t1(nxt,a2),self.t2(nxt,a2))
            y=r+c.gamma*(1-term)*valid*(qt if td3 else qt-self.log_alpha.exp().detach()*lp2)
        qloss=F.mse_loss(self.q1(o,a),y)+F.mse_loss(self.q2(o,a),y)
        cg=optimize(qloss,self.critic_opt,list(self.q1.parameters())+list(self.q2.parameters()),work=work,diagnostic=diagnostic)
        ag=aloss=entropy=None
        if not td3 or delayed:
            critics=list(self.q1.parameters())+list(self.q2.parameters())
            for p in critics:p.requires_grad_(False)
            try:
                if td3:
                    mu,_=self.actor.distribution(o);an=self.actor.transform(mu)[0]
                    aloss=-self.q1(o,an).mean()
                else:
                    an,_,lp=self.actor.sample(o,self.exploration)
                    aloss=(self.log_alpha.exp().detach()*lp-torch.minimum(self.q1(o,an),self.q2(o,an))).mean()
                    entropy=float(-lp.detach().mean()) if diagnostic else None
                ag=optimize(aloss,self.actor_opt,(p for p in self.actor.parameters() if p.requires_grad),work=work,diagnostic=diagnostic);self.actor_steps+=1
            finally:
                for p in critics:p.requires_grad_(True)
        if not td3:
            tloss=-(self.log_alpha*(lp.detach()-20.)).mean();optimize(tloss,self.alpha_opt,[self.log_alpha],work=work,diagnostic=diagnostic)
            with torch.no_grad():self.log_alpha.clamp_(math.log(1e-8),0.)
        if not td3 or delayed:
            pairs=[(self.q1,self.t1),(self.q2,self.t2)]
            if td3:pairs.append((self.actor,self.actor_target))
            with torch.no_grad():
                for src,dst in pairs:
                    for p,t in zip(src.parameters(),dst.parameters()):t.mul_(1-c.tau).add_(p,alpha=c.tau)
            finite((p for _,dst in pairs for p in dst.parameters()),'targets')
        self.cycles+=1;self.optimizer_steps+=1+int(delayed) if td3 else 3
        self.last=dict(cycles=self.cycles,critic_loss=float(qloss.detach()) if diagnostic else None,actor_loss=float(aloss.detach()) if diagnostic and aloss is not None else None,
            critic_gradient=cg,actor_gradient=ag,entropy=entropy,alpha=float(self.log_alpha.exp().detach()) if diagnostic and not td3 else None,
            reward_mean=float(r.mean()) if diagnostic else None,q_abs=float(qt.abs().mean()) if diagnostic else None,target_abs=float(y.abs().mean()) if diagnostic else None,
            replay_draws=self.replay.draws,actor_steps=self.actor_steps,optimizer_steps=self.optimizer_steps)
        if td3:self.last['target_smoothing_abs_max']=float(noise.abs().max()) if diagnostic else None
        return self.last
    def ppo_minibatch(self,buffer,work):
        c=self.c
        if 'adv' not in buffer:
            adv,ret=gae(buffer['reward'],buffer['value'],buffer['next_value'],buffer['term'],buffer['trunc'])
            buffer.update(adv=((adv-adv.mean())/(adv.std(ddof=0)+1e-8)).astype(np.float32),ret=ret.astype(np.float32),
                          epoch=0,cursor=0,permutation=self.minibatches.permutation(c.rollout))
        ids=buffer['permutation'][buffer['cursor']:buffer['cursor']+c.minibatch]
        o=self.tensor(np.asarray(buffer['obs'])[ids]);z=self.tensor(np.asarray(buffer['latent'])[ids]);old=self.tensor(np.asarray(buffer['logp'])[ids]).reshape(-1,1)
        adv=self.tensor(buffer['adv'][ids]).reshape(-1,1);ret=self.tensor(buffer['ret'][ids]).reshape(-1,1)
        lp=self.actor.log_prob(o,z);policy,vloss,ratio=ppo_terms(lp,old,adv,self.value(o),ret)
        params=list(self.actor.parameters())+list(self.value.parameters())
        gn=optimize(policy+.5*vloss,self.opt,params,.5,work=work)
        self.optimizer_steps+=1;self.actor_steps+=1
        self.last=dict(policy_loss=float(policy.detach()),value_loss=float(vloss.detach()),entropy=float(-lp.detach().mean()),
            approx_KL=float(((ratio-1)-(lp-old)).detach().mean()),clip_fraction=float(((ratio-1).abs()>.2).float().mean()),gradient_norm=gn)
        buffer['cursor']+=len(ids)
        if buffer['cursor']>=c.rollout:
            buffer['epoch']+=1;buffer['cursor']=0
            if buffer['epoch']<c.epochs:buffer['permutation']=self.minibatches.permutation(c.rollout)
        return buffer['epoch']>=c.epochs
    def state(self):
        return dict(config=self.c.dictionary(),seed=self.seed,networks={n:cpu_tree(getattr(self,n).state_dict()) for n in self.network_names},
            optimizers={n:cpu_tree(getattr(self,n).state_dict()) for n in self.opt_names},
            log_alpha=cpu_tree(self.log_alpha) if self.c.algorithm=='SAC' else None,
            exploration=self.exploration.get_state().cpu(),smoothing=self.smoothing.get_state().cpu(),
            minibatches=copy.deepcopy(self.minibatches.bit_generator.state),replay=self.replay.state() if self.replay else None,
            cycles=self.cycles,optimizer_steps=self.optimizer_steps,actor_steps=self.actor_steps,last=copy.deepcopy(self.last),global_rng=global_rng())
    def restore(self,s):
        if s['config']!=self.c.dictionary() or s['seed']!=self.seed:raise ValueError('Learner identity mismatch')
        for n,v in s['networks'].items():getattr(self,n).load_state_dict(v)
        if s['log_alpha'] is not None:
            with torch.no_grad():self.log_alpha.copy_(s['log_alpha'].to(self.device))
        for n,v in s['optimizers'].items():getattr(self,n).load_state_dict(v)
        self.exploration.set_state(s['exploration'].cpu());self.smoothing.set_state(s['smoothing'].cpu())
        self.minibatches.bit_generator.state=copy.deepcopy(s['minibatches'])
        if self.replay:self.replay.restore(s['replay'])
        self.cycles=s['cycles'];self.optimizer_steps=s['optimizer_steps'];self.actor_steps=s['actor_steps'];self.last=s['last']
        restore_global(s['global_rng'])
