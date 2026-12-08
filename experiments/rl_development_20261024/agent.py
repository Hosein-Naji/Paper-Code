"""CPU SAC using verified Actor/QNetwork; plain array replay and explicit diagnostics."""
import copy,io,time,math,dataclasses
import torch
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
import numpy as np
from .common import *
from experiments.final_rl_bakeoff.sac_runtime import Actor,QNetwork
from experiments.foundation_revision_20261024.learning import bellman_target
from experiments.foundation_revision_20261024.accounting import action_to_holdings
def neutral(network,critic=False):
 layer=network.net[0][0] if critic else network.trunk[0]
 with torch.no_grad():layer.weight[:,17:46]=0
def tensor_hash(state):
 import hashlib
 return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in state.values())).hexdigest()
class Replay:
 FIELDS=('obs','action','reward','next_obs','terminated','truncated','valid')
 def __init__(self,capacity,seed):
  self.capacity=capacity;self.size=0;self.ptr=0;self.rng=np.random.default_rng(seed);self.draws=0;self.last_indices=np.array([],dtype=np.int64)
  self.arrays={n:np.zeros((capacity,d),dtype=np.bool_ if n=='valid' else np.float32) for n,d in zip(self.FIELDS,[60,14,1,60,1,1,1])}
 def add(self,o,a,r,nxt,term,trunc,valid):
  if term and trunc or not term and not valid:raise ValueError('Invalid continuation masks')
  if np.shape(o)!=(60,) or np.shape(nxt)!=(60,) or not np.isfinite(np.r_[o,a,r,nxt]).all():raise ValueError('Invalid replay values')
  action_to_holdings(a)
  if not term and (abs(np.sum(nxt[46:])-1)>1e-6 or (nxt[46:]<0).any()):raise ValueError('Missing next holdings')
  for name,v in zip(self.FIELDS,[o,a,r,nxt,term,trunc,valid]):self.arrays[name][self.ptr]=v
  self.ptr=(self.ptr+1)%self.capacity;self.size=min(self.size+1,self.capacity)
 def sample(self,batch):
  self.last_indices=self.rng.integers(0,self.size,size=batch);self.draws+=batch
  return [torch.as_tensor(self.arrays[n][self.last_indices]) for n in self.FIELDS]
 def state(self):return {'capacity':self.capacity,'size':self.size,'ptr':self.ptr,'arrays':{n:v[:self.size].copy() for n,v in self.arrays.items()},'rng':copy.deepcopy(self.rng.bit_generator.state),'draws':self.draws,'last_indices':self.last_indices.copy()}
 def restore(self,s):
  if s['capacity']!=self.capacity or s['size']>self.capacity or not 0<=s['ptr']<self.capacity:raise ValueError('Replay capacity/schema mismatch')
  self.size=s['size'];self.ptr=s['ptr']
  for n,v in s['arrays'].items():self.arrays[n][:self.size]=v
  self.rng.bit_generator.state=copy.deepcopy(s['rng']);self.draws=s['draws'];self.last_indices=s['last_indices'].copy()
class Agent:
 def __init__(self,seed,config,actor_state=None):
  self.config=config;self.seed=seed;self.device='cpu';streams=np.random.SeedSequence([20260907,int(seed)]).spawn(5);self.streams=[int(s.generate_state(1,dtype=np.uint32)[0]) for s in streams]
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(self.streams[0]);self.actor=Actor(60,13,config.hidden);self.q1=QNetwork(60,14,config.hidden);self.q2=QNetwork(60,14,config.hidden)
  neutral(self.actor);neutral(self.q1,True);neutral(self.q2,True)
  if actor_state is not None:self.actor.load_state_dict(actor_state)
  self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2)
  for p in list(self.t1.parameters())+list(self.t2.parameters()):p.requires_grad_(False)
  self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=config.actor_lr);self.critic_opt=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=config.critic_lr);self.log_alpha=torch.tensor(math.log(config.init_alpha),requires_grad=True);self.alpha_opt=torch.optim.Adam([self.log_alpha],lr=config.alpha_lr);self.exploration=torch.Generator().manual_seed(self.streams[1]);self.replay=Replay(config.capacity,self.streams[2]);self.updates=0
 @property
 def alpha(self):return self.log_alpha.exp().detach()
 @torch.no_grad()
 def act(self,obs,deterministic=False):
  a,_,lp=self.actor.sample(torch.as_tensor(np.asarray(obs,np.float32)).unsqueeze(0),self.exploration,deterministic);self.finite(a,'action');self.finite(lp,'log probability');action=a[0].numpy();action_to_holdings(action);return action
 def finite(self,x,name):
  if not bool(torch.isfinite(x).all()):raise FloatingPointError('Nonfinite '+name)
 def step_optimizer(self,loss,opt,params,name):
  self.finite(loss,name+' loss');opt.zero_grad(set_to_none=True);loss.backward();grads=[p.grad for p in params if p.grad is not None]
  if not grads:raise FloatingPointError('Missing '+name+' gradients')
  for g in grads:self.finite(g,name+' gradient')
  norm=float(torch.sqrt(sum((g*g).sum() for g in grads)));opt.step()
  for p in params:self.finite(p,name+' parameter')
  return norm
 def update(self):
  o,a,r,o2,term,trunc,valid=self.replay.sample(self.config.batch_size);c=self.config
  with torch.no_grad():
   a2,_,lp2=self.actor.sample(o2,self.exploration);self.finite(lp2,'next log probability');qt=torch.minimum(self.t1(o2,a2),self.t2(o2,a2));ent=-self.alpha*lp2;y=bellman_target(r,qt+ent,term,gamma=c.gamma,bootstrap_valid=valid);self.finite(y,'TD target')
  q1,q2=self.q1(o,a),self.q2(o,a);cl=torch.nn.functional.mse_loss(q1,y)+torch.nn.functional.mse_loss(q2,y);cg=self.step_optimizer(cl,self.critic_opt,list(self.q1.parameters())+list(self.q2.parameters()),'critic')
  an,_,lp=self.actor.sample(o,self.exploration);qn=torch.minimum(self.q1(o,an),self.q2(o,an));al=(self.alpha*lp-qn).mean();ag=self.step_optimizer(al,self.actor_opt,list(self.actor.parameters()),'actor');tl=-(self.log_alpha*(lp.detach()+c.target_entropy)).mean();tg=self.step_optimizer(tl,self.alpha_opt,[self.log_alpha],'temperature')
  with torch.no_grad():
   self.log_alpha.clamp_(math.log(1e-8),math.log(1))
   for src,dst in [(self.q1,self.t1),(self.q2,self.t2)]:
    for p,t in zip(src.parameters(),dst.parameters()):t.mul_(1-c.tau).add_(p,alpha=c.tau)
  self.updates+=1
  self.last_update_debug={'TD_targets':y.detach().numpy().copy(),'next_sampled_actions':a2.detach().numpy().copy(),'actor_sampled_actions':an.detach().numpy().copy(),'batch_rewards':r.numpy().copy(),'sampled_batch_indices':self.replay.last_indices.copy()}
  return {'update':self.updates,'critic_loss':float(cl.detach()),'actor_loss':float(al.detach()),'temperature_loss':float(tl.detach()),'critic_grad_norm':cg,'actor_grad_norm':ag,'temperature_grad_norm':tg,'alpha':float(self.alpha),'entropy_sample':float(-lp.detach().mean()),'reward_mean':float(r.mean()),'reward_abs_mean':float(r.abs().mean()),'TD_target_mean':float(y.mean()),'TD_target_abs_mean':float(y.abs().mean()),'Q_abs_mean':float(qt.abs().mean()),'entropy_term_abs_mean':float(ent.abs().mean()),'entropy_to_reward_abs':float(ent.abs().mean()/(r.abs().mean()+1e-12)),'entropy_to_Q_abs':float(ent.abs().mean()/(qt.abs().mean()+1e-12)),'replay_size':self.replay.size,'replay_draws':self.replay.draws,'truncation_fraction':float(trunc.mean()),'action_exposure_mean':float(an[:,-1].detach().mean()),'action_composition_HHI':float((an[:,:13].detach()**2).sum(1).mean())}
 def state(self):return {'config':self.config.dictionary(),'seed':self.seed,'networks':{n:copy.deepcopy(getattr(self,n).state_dict()) for n in ['actor','q1','q2','t1','t2']},'optimizers':{n:copy.deepcopy(getattr(self,n).state_dict()) for n in ['actor_opt','critic_opt','alpha_opt']},'log_alpha':self.log_alpha.detach().clone(),'exploration_rng':self.exploration.get_state().clone(),'replay':self.replay.state(),'updates':self.updates}
 def restore(self,s):
  if s['config']!=self.config.dictionary() or s['seed']!=self.seed:raise ValueError('Wrong config or paired seed')
  for n,v in s['networks'].items():getattr(self,n).load_state_dict(v)
  for n,v in s['optimizers'].items():getattr(self,n).load_state_dict(v)
  with torch.no_grad():self.log_alpha.copy_(s['log_alpha'])
  self.exploration.set_state(s['exploration_rng']);self.replay.restore(s['replay']);self.updates=s['updates']
def atomic_torch(path,obj,*,interrupt_before_replace=False):
 path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.pending')
 with tmp.open('wb') as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
 if interrupt_before_replace:raise Interrupted('Injected checkpoint write interruption')
 atomic_replace(tmp,path)
def checkpoint(path,identity,agent,env,obs,loop,purpose):
 obj={'schema':SCHEMA,'format':'plain_arrays/v1','purpose':purpose,'engineering_only':purpose!='user_pilot_development','identity':identity,'identity_hash':object_hash(identity),'agent':agent.state(),'env':env.state(),'obs':np.asarray(obs).copy(),'loop':copy.deepcopy(loop)};atomic_torch(path,obj);return sha(path)
def load_checkpoint(path,identity,agent,env,purpose):
 s=torch.load(path,map_location='cpu',weights_only=False)
 if s.get('schema')!=SCHEMA or s.get('format')!='plain_arrays/v1' or s.get('purpose')!=purpose or s.get('engineering_only')!=(purpose!='user_pilot_development') or s.get('identity')!=identity or s.get('identity_hash')!=object_hash(identity):raise ValueError('Checkpoint config/data/arm/recipe/seed/purpose/provenance mismatch; no migration of old engineering states')
 agent.restore(s['agent']);env.restore(s['env']);return s['obs'].copy(),copy.deepcopy(s['loop'])
