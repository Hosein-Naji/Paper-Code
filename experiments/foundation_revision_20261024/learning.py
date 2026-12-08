"""Discounted continuing SAC; only verified Actor/QNetwork primitives reused."""
import copy,math,dataclasses
import numpy as np
import torch
from experiments.final_rl_bakeoff.sac_runtime import Actor,QNetwork
from .contracts import SCHEMA,LearningConfig,ContractError,InvalidData

def bellman_target(reward,soft_next,terminated,*,gamma,bootstrap_valid):
 if not bool(torch.all(bootstrap_valid | terminated.bool())):raise ContractError('Missing next state cannot be a continuing sample')
 return reward+gamma*(1-terminated)*soft_next

class Replay:
 def __init__(self,capacity,seed):self.rows=[];self.capacity=capacity;self.ptr=0;self.rng=np.random.default_rng(seed)
 def add(self,obs,action,reward,nxt,terminated,truncated,*,bootstrap_valid,status):
  if status not in ('continuing','chunk_end','data_censored_valid_last_transition','economic_terminal'):raise ContractError('Exceptions/invalid data are not replay samples')
  if terminated and truncated or not terminated and not bootstrap_valid:raise ContractError('Invalid terminal/bootstrap mask')
  for v in [obs,action,[reward],nxt]:
   if not np.isfinite(v).all():raise InvalidData('Nonfinite replay sample')
  if np.asarray(obs).shape!=(60,) or np.asarray(nxt).shape!=(60,) or not terminated and not np.any(np.asarray(nxt)[46:60]):raise ContractError('Invalid/zero next holdings state')
  row=(np.asarray(obs,np.float32).copy(),np.asarray(action,np.float32).copy(),float(reward),np.asarray(nxt,np.float32).copy(),float(terminated),float(truncated),bool(bootstrap_valid))
  if len(self.rows)<self.capacity:self.rows.append(row)
  else:self.rows[self.ptr]=row
  self.ptr=(self.ptr+1)%self.capacity
 def sample(self,batch,device):
  ids=self.rng.integers(0,len(self.rows),size=batch);r=[self.rows[i] for i in ids];a=[np.stack([v[k] for v in r]) for k in range(7)]
  return [torch.as_tensor(v if k in [0,1,3] else v.reshape(-1,1),device=device,dtype=torch.bool if k==6 else torch.float32) for k,v in enumerate(a)]

def finite_tensor(value,name):
 if not bool(torch.isfinite(value).all()):raise InvalidData('Nonfinite '+name)

class ContinuingSAC:
 def __init__(self,seed=11,config=None,capacity=105000,device='cpu'):
  self.config=config or LearningConfig();self.device=torch.device(device);self.seed=seed;streams=np.random.SeedSequence([20260907,int(seed)]).spawn(5);self.streams=[int(s.generate_state(1,dtype=np.uint32)[0]) for s in streams]
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(self.streams[0]);self.actor=Actor(60,13,self.config.hidden).to(self.device);self.q1=QNetwork(60,14,self.config.hidden).to(self.device);self.q2=QNetwork(60,14,self.config.hidden).to(self.device)
  self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2)
  for p in list(self.t1.parameters())+list(self.t2.parameters()):p.requires_grad_(False)
  c=self.config;self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=c.actor_lr);self.critic_opt=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=c.critic_lr);self.log_alpha=torch.tensor(math.log(c.init_alpha),requires_grad=True,device=self.device);self.alpha_opt=torch.optim.Adam([self.log_alpha],lr=c.alpha_lr);self.exploration=torch.Generator(device=self.device);self.exploration.manual_seed(self.streams[1]);self.replay=Replay(capacity,self.streams[2]);self.updates=0
 @property
 def alpha(self):return self.log_alpha.exp().detach()
 @torch.no_grad()
 def act(self,obs,deterministic=False):
  x=torch.as_tensor(np.asarray(obs,np.float32),device=self.device).unsqueeze(0);a,_,lp=self.actor.sample(x,self.exploration,deterministic);finite_tensor(a,'action');finite_tensor(lp,'action log probability');return a[0].cpu().numpy()
 def checked_step(self,loss,opt,params,name):
  finite_tensor(loss,name+' loss');opt.zero_grad(set_to_none=True);loss.backward();grads=[p.grad for p in params if p.grad is not None]
  if not grads:raise InvalidData('Missing '+name+' gradients')
  for g in grads:finite_tensor(g,name+' gradient')
  opt.step()
  for p in params:finite_tensor(p,name+' parameters')
 def update(self):
  o,a,r,o2,term,trunc,valid=self.replay.sample(self.config.batch_size,self.device);c=self.config
  with torch.no_grad():
   a2,_,lp2=self.actor.sample(o2,self.exploration);finite_tensor(lp2,'next log probability');soft=torch.min(self.t1(o2,a2),self.t2(o2,a2))-self.alpha*lp2;y=bellman_target(r,soft,term,gamma=c.gamma,bootstrap_valid=valid);finite_tensor(y,'target')
  q1,q2=self.q1(o,a),self.q2(o,a);cl=torch.nn.functional.mse_loss(q1,y)+torch.nn.functional.mse_loss(q2,y);self.checked_step(cl,self.critic_opt,list(self.q1.parameters())+list(self.q2.parameters()),'critic')
  an,_,lp=self.actor.sample(o,self.exploration);finite_tensor(lp,'actor log probability');qn=torch.min(self.q1(o,an),self.q2(o,an));al=(self.alpha*lp-qn).mean();self.checked_step(al,self.actor_opt,list(self.actor.parameters()),'actor');alpha_loss=-(self.log_alpha*(lp.detach()+c.target_entropy)).mean();self.checked_step(alpha_loss,self.alpha_opt,[self.log_alpha],'temperature')
  with torch.no_grad():
   self.log_alpha.clamp_(math.log(1e-8),math.log(1))
   for src,dst in [(self.q1,self.t1),(self.q2,self.t2)]:
    for p,t in zip(src.parameters(),dst.parameters()):t.mul_(1-c.tau).add_(p,alpha=c.tau)
  self.updates+=1;return {'critic_loss':float(cl.detach()),'actor_loss':float(al.detach()),'alpha_loss':float(alpha_loss.detach()),'alpha':float(self.alpha),'mean_target':float(y.mean()),'terminated_fraction':float(term.mean()),'truncated_fraction':float(trunc.mean())}
 def checkpoint(self,env,obs,identity,*,engineering=True):
  return {'schema':SCHEMA,'config_hash':self.config.identity(),'config':dataclasses.asdict(self.config),'engineering_only':engineering,'identity':identity,'seed':self.seed,'networks':{n:getattr(self,n).state_dict() for n in ['actor','q1','q2','t1','t2']},'optimizers':{n:getattr(self,n).state_dict() for n in ['actor_opt','critic_opt','alpha_opt']},'log_alpha':self.log_alpha.detach().clone(),'exploration_state':self.exploration.get_state(),'replay':copy.deepcopy(self.replay),'updates':self.updates,'env':env.state(),'obs':np.asarray(obs).copy()}
 def restore(self,s,env,identity,*,allow_engineering=False):
  if s.get('schema')!=SCHEMA or s.get('config_hash')!=self.config.identity() or s.get('identity')!=identity or s.get('seed')!=self.seed:raise ContractError('Checkpoint schema/input/accounting/learning mismatch; legacy checkpoint rejected')
  if s.get('engineering_only') and not allow_engineering:raise ContractError('Smoke checkpoint cannot initialize scientific policy')
  for n,v in s['networks'].items():getattr(self,n).load_state_dict(v)
  for n,v in s['optimizers'].items():getattr(self,n).load_state_dict(v)
  with torch.no_grad():self.log_alpha.copy_(s['log_alpha'])
  self.exploration.set_state(s['exploration_state']);self.replay=copy.deepcopy(s['replay']);self.updates=s['updates'];env.restore(s['env']);return s['obs'].copy()
