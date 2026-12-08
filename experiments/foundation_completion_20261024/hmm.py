"""Independent log-domain inference: exact zeros remain -inf, no epsilon floors."""
import numpy as np
from scipy.special import logsumexp,gammaln
def log_prob(p):
 p=np.asarray(p,float)
 if (p<0).any() or not np.isfinite(p).all():raise ValueError('Invalid probability')
 out=np.full_like(p,-np.inf);np.log(p,out=out,where=p>0);return out
def emissions(X,mu,var,nu):
 X=np.asarray(X);d=X.shape[1];diff=X[:,None,:]-mu[None,:,:];per_dim=diff**2/var[None,:,:];maha=per_dim.sum(2)
 return gammaln((nu+d)/2)[None,:]-gammaln(nu/2)[None,:]-.5*d*np.log(nu*np.pi)[None,:]-.5*np.log(var).sum(1)[None,:]-.5*(nu+d)[None,:]*np.log1p(maha/nu[None,:]),maha,per_dim
def log_forward_backward(logB,A,pi,*,log_A=None,log_pi=None):
 T,K=logB.shape;la=log_prob(A) if log_A is None else log_A;lp=log_prob(pi) if log_pi is None else log_pi;forward=np.empty_like(logB);scale=np.empty(T)
 row=lp+logB[0];scale[0]=logsumexp(row)
 if not np.isfinite(scale[0]):raise ValueError('All initial paths impossible')
 forward[0]=row-scale[0]
 for t in range(1,T):
  row=logsumexp(forward[t-1,:,None]+la,axis=0)+logB[t];scale[t]=logsumexp(row)
  if not np.isfinite(scale[t]):raise ValueError('All paths impossible; do not manufacture a probability')
  forward[t]=row-scale[t]
 backward=np.zeros_like(logB)
 for t in range(T-2,-1,-1):backward[t]=logsumexp(la+logB[t+1][None,:]+backward[t+1][None,:],axis=1)-scale[t+1]
 lg=forward+backward;lg-=logsumexp(lg,axis=1,keepdims=True);gamma=np.exp(lg);log_xi=np.empty((T-1,K,K))
 for t in range(T-1):
  row=forward[t,:,None]+la+logB[t+1][None,:]+backward[t+1][None,:];log_xi[t]=row-logsumexp(row)
 # Preserve log expected counts even when a returned probability underflows.
 log_counts=logsumexp(log_xi,axis=0)
 return {'ll':float(scale.sum()),'filtered':np.exp(forward),'log_filtered':forward,'smoothed':gamma,'log_smoothed':lg,'xi':np.exp(log_xi),'log_xi':log_xi,'log_counts':log_counts,'counts':np.exp(log_counts)}
def robust_duration(A):
 result=[]
 for k in range(len(A)):
  exit=float(np.sum(np.delete(A[k],k)));log10=-float(np.log10(exit)) if exit>0 else None
  result.append({'exit_probability':exit,'exact_zero_exit':exit==0,'rounded_unit_diagonal':bool(A[k,k]==1),'log10_expected_duration':log10,'expected_duration':float(1/exit) if exit>=np.finfo(float).tiny else None,'duration_overflows_or_infinite':exit<np.finfo(float).tiny})
 return result
def duration_from_log_transition(log_A):
 result=[]
 for k in range(len(log_A)):
  le=float(logsumexp(np.delete(log_A[k],k)));result.append({'log_exit_probability':le,'log10_expected_duration':-le/np.log(10) if np.isfinite(le) else None,'exact_zero_exit_in_model':bool(np.isneginf(le)),'expected_duration':float(np.exp(-le)) if np.isfinite(le) and -le<np.log(np.finfo(float).max) else None,'display_exit_underflows':bool(np.isfinite(le) and np.exp(le)==0)})
 return result
def transition_map(counts,pseudocount=.5):
 numerator=np.asarray(counts,float)+pseudocount
 if (numerator<0).any() or (numerator.sum(1)<=0).any():raise ValueError('Unidentified transition row')
 return numerator/numerator.sum(1,keepdims=True)

class LogStudentHMM:
 """Arithmetic-repaired reference or ONE symmetric transition-MAP candidate.

 Existing multivariate-t emission generalized EM/nu/scale regularizer retained.
 Transition and initial probabilities retain their log representation even when
 printing exp(log_A) rounds/underflows. No epsilon transition floor.
 """
 def __init__(self,seed,pseudocount=0.,n_iter=200,tol=1e-5):
  self.seed=seed;self.pseudocount=pseudocount;self.n_iter=n_iter;self.tol=tol;self.trace=[]
 def infer(self,X):return log_forward_backward(emissions(X,self.mu,self.var,self.nu)[0],self.A,self.pi,log_A=self.log_A,log_pi=self.log_pi)
 def fit(self,X):
  from src.regime_engines import _kmeans_init,StudentTHMMDiagonal
  self.pi,self.A,self.mu,self.var,_=_kmeans_init(X,2,self.seed);self.log_A=log_prob(self.A);self.log_pi=log_prob(self.pi);self.nu=np.full(2,8.);d=X.shape[1];nu_helper=StudentTHMMDiagonal(2);previous=None;self.converged=False
  for iteration in range(1,self.n_iter+1):
   lb,maha,_=emissions(X,self.mu,self.var,self.nu);out=log_forward_backward(lb,self.A,self.pi,log_A=self.log_A,log_pi=self.log_pi);g=out['smoothed'];w=(self.nu[None,:]+d)/(self.nu[None,:]+maha)
   self.log_pi=out['log_smoothed'][0];self.pi=np.exp(self.log_pi)
   numerator=out['log_counts'] if self.pseudocount==0 else np.logaddexp(out['log_counts'],np.log(self.pseudocount));self.log_A=numerator-logsumexp(numerator,axis=1,keepdims=True);self.A=np.exp(self.log_A)
   for k in range(2):
    Ni=g[:,k].sum();gw=g[:,k]*w[:,k];self.mu[k]=(gw[:,None]*X).sum(0)/max(gw.sum(),1e-12);self.var[k]=(gw[:,None]*(X-self.mu[k])**2).sum(0)/max(Ni,1e-12)+1e-6;self.nu[k]=nu_helper._update_nu(g[:,k],w[:,k],Ni,d,self.nu[k])
   post=self.infer(X);prior=float(self.pseudocount*self.log_A.sum()) if self.pseudocount else 0.;objective=post['ll']+prior;delta=objective-previous if previous is not None else None
   self.trace.append({'iteration':iteration,'data_log_likelihood':post['ll'],'transition_log_prior_without_constant':prior,'objective':objective,'objective_change':delta,'data_ll_before_mstep':out['ll']})
   if delta is not None and abs(delta)<self.tol:self.converged=True;break
   previous=objective
  return self
 def arrays(self):return {k:getattr(self,k) for k in ['pi','A','mu','var','nu','log_A','log_pi']}
