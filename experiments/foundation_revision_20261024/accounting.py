"""Only daily accounting kernel for every consumer; closes after old return."""
import numpy as np
from .contracts import holdings,ContractError,InvalidData,Insolvency

def action_to_holdings(action):
 a=np.asarray(action,float)
 if a.shape!=(14,) or not np.isfinite(a).all() or (a[:13]<0).any() or abs(a[:13].sum()-1)>1e-6 or not 0<=a[-1]<=1:raise ContractError('Invalid composition/exposure action')
 composition=a[:13]/a[:13].sum() # Actor outputs float32; normalize before dollar accounting.
 result=np.r_[composition*a[-1],1-a[-1]]
 return holdings(result/result.sum())

def holdings_to_action(h):
 h=holdings(h);e=h[:13].sum();return np.r_[h[:13]/e if e>1e-12 else np.full(13,1/13),e]

def ensemble_target(actions):return holdings(np.mean([action_to_holdings(a) for a in actions],axis=0))

def daily_close(h,wealth,risky_return,rf,*,target=None,fee_rate=.001):
 h=holdings(h);r=np.asarray(risky_return,float)
 if r.shape!=(13,) or not np.isfinite(r).all() or not np.isfinite(rf) or (r < -1).any() or rf < -1 or not np.isfinite(wealth) or wealth<=0:raise InvalidData('Invalid numerical/market data; not a reward sample')
 g=float(h[:13]@r+h[-1]*rf)
 if 1+g<=0:raise Insolvency('Genuine zero/nonpositive gross wealth; distinct from censoring/errors')
 prewealth=wealth*(1+g);pre=holdings(h*np.r_[1+r,1+rf]/(1+g));post=pre.copy();turnover=fee=0.;trades=np.zeros(14)
 if target is not None:
  post=holdings(target);turnover=float(np.abs(post[:13]-pre[:13]).sum());fee=fee_rate*turnover
  if not 0<=fee<1:raise ContractError('Invalid fee fraction')
  after=prewealth*(1-fee);trades=after*post-prewealth*pre
 else:after=prewealth
 residual=float(trades.sum()+prewealth*fee)
 if abs(residual)>1e-10*max(1,prewealth):raise ContractError('Signed dollar financing failed')
 return post,after,{'gross_return':g,'net_return':(1+g)*(1-fee)-1,'turnover_weight_distance':turnover,'fee_fraction_pretrade_wealth':fee,'fee_dollars':prewealth*fee,'pretrade_wealth':prewealth,'pretrade':pre.tolist(),'posttrade':post.tolist(),'signed_dollar_trades':trades.tolist(),'financing_residual':residual}

def target_retention(proposed,previous_target,*,width=.02):
 p=holdings(proposed)
 return holdings(previous_target) if previous_target is not None and np.abs(p[:13]-holdings(previous_target)[:13]).sum()<width else p

def actual_no_trade(proposed,current,*,width=.02):
 p=holdings(proposed);h=holdings(current)
 return h if np.abs(p[:13]-h[:13]).sum()<width else p

def exact_dollar_comparator(h,w,k=.001):
 h=holdings(h);w=holdings(w);lo,hi=0.,2*k
 for _ in range(80):
  c=(lo+hi)/2;v=c-k*np.abs((1-c)*w[:13]-h[:13]).sum()
  if v>0:hi=c
  else:lo=c
 return (lo+hi)/2
