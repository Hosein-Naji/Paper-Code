"""Construction interface only; unsettled scientific pathways fail explicitly."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from .contracts import ContractError,PendingScientificDecision
from .accounting import daily_close

def covariance_mixture(prob,means,covs):
 q=np.asarray(prob,float);means=np.asarray(means,float);covs=np.asarray(covs,float)
 if q.shape!=(2,) or (q<0).any() or abs(q.sum()-1)>1e-10 or means.shape[0]!=2 or covs.shape!=(2,means.shape[1],means.shape[1]):raise ContractError('Invalid state matrix interface')
 mean=q@means;d=means-mean;mix=np.einsum('k,kij->ij',q,covs)+np.einsum('k,ki,kj->ij',q,d,d)
 if not np.isfinite(mix).all() or np.linalg.eigvalsh(mix).min() < -1e-10:raise ContractError('Invalid mixture covariance')
 return mean,mix

def validate_training_holding_rows(signal_dates,return_start,return_end,cutoff):
 if np.any(pd.to_datetime(return_start)<=pd.to_datetime(signal_dates)) or np.any(pd.to_datetime(return_end)>pd.Timestamp(cutoff)):raise ContractError('Holding-return estimates require prospective in-cutoff intervals')

def capped_gmv_fixture(cov,caps):
 cov=np.asarray(cov,float);caps=np.asarray(caps,float);n=len(caps)
 if cov.shape!=(n,n) or not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min()<=0 or caps.sum()<1:raise ContractError('Invalid solver input')
 r=minimize(lambda w:float(w@cov@w),np.full(n,1/n),bounds=list(zip(np.zeros(n),caps)),constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP',options={'ftol':1e-12,'maxiter':1500})
 if not r.success:raise ContractError('Solver failure: '+r.message)
 return r.x

def scientific_conventional_entry(*args,**kwargs):
 raise PendingScientificDecision('Choose prospective holding covariance mapping/state means and J cash/cap opportunity set before C0/C1/Cmean performance use')

def fixture_covariance(rolling,means,covs,live,train_constant,mode,*,outer=.25):
 if mode=='C0':return np.asarray(rolling,float)
 if mode not in ('C1','Cmean'):raise ContractError('Unknown construction')
 weight=live if mode=='C1' else train_constant
 return (1-outer)*np.asarray(rolling)+outer*covariance_mixture([1-weight,weight],means,covs)[1]

# All consumers import the identical kernel, without an old T0 wrapper.
rl_daily_accounting=conventional_daily_accounting=passive_daily_accounting=ensemble_daily_accounting=daily_close
