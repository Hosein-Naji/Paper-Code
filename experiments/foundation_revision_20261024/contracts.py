from dataclasses import dataclass,asdict
import hashlib,json
import numpy as np

SCHEMA='foundation_20261024/v1'
ARMS=('B','Bz','BX','BXz')
SLEEVES=('NoDur','Durbl','Manuf','Enrgy','Chems','BusEq','Telcm','Utils','Shops','Hlth','Money','Other','VUSTX')
FEATURES=('market_mean5','market_mean21','market_mom63','market_mom126','spread_mean21','market_log_rv5','market_log_rv21','market_log_rv63','market_down21','market_down_semivar21','vol_of_vol21','avg_corr63','pc1_share63','equity_bond_corr63','vix','credit','term')
B_NAMES=tuple(sorted([s+'_vol21' for s in SLEEVES[:-1]]+['market_vol21','market_vol63','avg_corr_63','pc1_share_63','market_drawdown']))
OBS_NAMES=B_NAMES+tuple('X:'+x for x in FEATURES)+tuple('reserved_zero:'+str(i) for i in range(11))+('standardized_filtered_p_high',)+tuple('current_holding:'+s for s in SLEEVES)+('current_holding:cash',)
class ContractError(ValueError):pass
class DataCensoring(RuntimeError):pass
class InvalidData(RuntimeError):pass
class Insolvency(RuntimeError):pass
class PendingScientificDecision(RuntimeError):pass

@dataclass(frozen=True)
class LearningConfig:
 schema:str=SCHEMA
 gamma:float=.99
 hidden:tuple=(128,128)
 actor_lr:float=.0003
 critic_lr:float=.0003
 alpha_lr:float=.00003
 tau:float=.005
 init_alpha:float=.001
 target_entropy:float=-20.
 batch_size:int=256
 chunk_decisions:int=52
 fee_rate:float=.001
 reward_quadratic:float=2.5
 observation_dim:int=60
 def __post_init__(self):
  if not 0<self.gamma<1:raise ContractError('Discounted continuing path requires 0 < gamma < 1')
  if self.observation_dim!=len(OBS_NAMES):raise ContractError('Named observation map mismatch')
 def identity(self):return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()

def holdings(value):
 h=np.asarray(value,float)
 if h.shape!=(14,) or not np.isfinite(h).all() or (h<0).any() or abs(h.sum()-1)>1e-8:raise ContractError('Expected fourteen finite long-only normalized holdings')
 return h/h.sum()

def observation(b,x,z,h,arm):
 if arm not in ARMS:raise ContractError('Unknown information arm')
 b=np.asarray(b,float);x=np.asarray(x,float)
 if b.shape!=(17,) or x.shape!=(17,) or not np.isfinite(b).all() or not np.isfinite(x).all() or not np.isfinite(z):raise InvalidData('Invalid exogenous input')
 return np.r_[b,x if arm in ('BX','BXz') else np.zeros(17),np.zeros(11),z if arm in ('Bz','BXz') else 0.,holdings(h)].astype(np.float32)

def teacher_input_adapter(b,x,z,h,arm,*,schema):
 if schema!=SCHEMA:raise ContractError('Legacy previous-action teacher is incompatible; refit authorized teacher later')
 return observation(b,x,z,h,arm)

def require_final_protocol(choices=None):
 raise PendingScientificDecision('No performance campaign: H policy history, I generated states, J conventional opportunities and K evaluation role remain unselected')
