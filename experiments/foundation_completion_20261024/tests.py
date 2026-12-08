import io,unittest,itertools
import torch
torch.set_num_threads(1)
import numpy as np
from .common import *
from .hmm import *
from experiments.foundation_revision_20261024.tests_acceptance import Acceptance
from experiments.foundation_revision_20261024.accounting import action_to_holdings,daily_close
from experiments.foundation_revision_20261024.contracts import ContractError
from src.regime_engines import fb_stable

class CompletionTests(unittest.TestCase):
 def test_portable_checkpoint_has_no_main_replay_object(self):
  import pickle
  from .learning_check import CompletionSAC,environment
  agent=CompletionSAC(11,capacity=2);env=environment('B');obs=env.reset();s=agent.checkpoint(env,obs,{'fixture':'portable-no-updates'});self.assertIsInstance(s['replay'],dict);self.assertEqual(s['checkpoint_format'],'plain_replay/v2');payload=pickle.dumps(s);self.assertNotIn(b'ObservedReplay',payload);self.assertNotIn(b'__main__',payload)
  restored=agent.restore(pickle.loads(payload),env,{'fixture':'portable-no-updates'},allow_engineering=True);np.testing.assert_array_equal(restored,obs)
 def test_conventional_solver_risk_units_caps_and_cash(self):
  from .conventional import solve_gmv,exposure_from_risk,retain_full
  w,r=solve_gmv(np.diag([1.,4.]),[1.,1.]);np.testing.assert_allclose(w,[.8,.2],atol=1e-7);self.assertLess(r['KKT_scaled_residual'],1e-6)
  cap,_=solve_gmv(np.diag([1.,4.]),[.6,1.]);np.testing.assert_allclose(cap,[.6,.4],atol=1e-7)
  e=exposure_from_risk(.1,.2);self.assertEqual(e,.5);self.assertEqual(exposure_from_risk(.1,0.),1.);self.assertEqual(exposure_from_risk(.1,.05),1.)
  with self.assertRaises(ContractError):exposure_from_risk(0,.1)
  with self.assertRaises(ContractError):solve_gmv(np.eye(2),[.2,.2])
  # Full-weight band counts both risky and residual cash: .03 > .02.
  previous=np.array([.5,.5]);proposed=np.array([.515,.485]);np.testing.assert_array_equal(retain_full(proposed,previous),proposed)
  np.testing.assert_array_equal(retain_full(np.array([.505,.495]),previous),previous)
 def test_pending_holding_returns_not_used_and_excess_identity(self):
  import pandas as pd
  from .conventional import holding_returns,weighted_moments
  dates=pd.to_datetime(['2014-01-03','2014-01-06','2014-01-07','2014-01-10','2014-01-13','2014-01-17','2014-01-20']);u=pd.DataFrame(np.tile([.0,.0],(7,1)),index=dates);u.loc['2014-01-06']=.5;u.loc['2014-01-07']=[.1,.2];u.loc['2014-01-13']=[.02,.03];rf=pd.Series(.001,index=dates);calendar,Y,raw=holding_returns(u,rf,dates[[0,3,5]])
  self.assertEqual(str(calendar.return_start.iloc[0].date()),'2014-01-07');self.assertEqual(str(calendar.return_end.iloc[0].date()),'2014-01-13');self.assertFalse(bool((calendar.return_end<=pd.Timestamp('2014-01-10')).iloc[0]));self.assertAlmostEqual(raw[0,0],1.1*1.02-1)
  shape=np.array([.4,.6]);e=.3;c=calendar.cash_return.iloc[0];self.assertAlmostEqual(e*(shape@raw[0])+(1-e)*c-c,e*(shape@Y[0]))
  means,covs,pooled,support=weighted_moments(np.array([[.1,.2],[.2,.1],[.05,.12],[.15,.08]]),np.array([.1,.9,.2,.8]));self.assertTrue(all(np.linalg.eigvalsh(C).min()>0 for C in covs));self.assertAlmostEqual(support[0]['weight_sum'],2.)
 def test_close_float32_valid_and_genuine_invalid(self):
  valid=np.r_[np.full(13,1/13),.567].astype(np.float32);original=valid.copy();w=action_to_holdings(valid);np.testing.assert_array_equal(original,valid);self.assertAlmostEqual(w.sum(),1,places=15)
  _,_,row=daily_close(np.r_[np.full(13,.5/13),.5],100,np.full(13,.002),.0001,target=w);self.assertLess(abs(row['financing_residual']),1e-12)
  for invalid in [np.r_[np.full(13,.1),.5],np.r_[np.full(13,1/13),1.001],np.r_[np.full(13,1/13),-.001],np.r_[-.1,np.full(12,1.1/12),.5],np.full(14,np.nan)]:
   with self.assertRaises(ContractError):action_to_holdings(invalid)
 def test_log_fb_enumerated_toy(self):
  A=np.array([[.7,.3],[.2,.8]]);pi=np.array([.6,.4]);B=np.array([[.9,.1],[.2,.8],[.6,.4]]);out=log_forward_backward(np.log(B),A,pi);paths=list(itertools.product(range(2),repeat=3));mass=np.array([pi[s[0]]*B[0,s[0]]*A[s[0],s[1]]*B[1,s[1]]*A[s[1],s[2]]*B[2,s[2]] for s in paths]);mass/=mass.sum();g=np.zeros((3,2));xi=np.zeros((2,2,2))
  for s,w in zip(paths,mass):
   for t,k in enumerate(s):g[t,k]+=w
   for t in range(2):xi[t,s[t],s[t+1]]+=w
  np.testing.assert_allclose(out['smoothed'],g,atol=1e-14);np.testing.assert_allclose(out['xi'],xi,atol=1e-14)
  ll,sg,sxi=fb_stable(np.log(B),np.repeat(A[None],3,axis=0),pi);self.assertAlmostEqual(ll,out['ll'],places=14);np.testing.assert_allclose(sg,g,atol=1e-14)
 def test_log_fb_underflow_recovery_and_exact_zero(self):
  # Multiplying exp(-1000) loses a possible state in a scaled implementation.
  logB=np.array([[0.,-1000.],[-1000.,0.]]);A=np.eye(2);out=log_forward_backward(logB,A,[.5,.5]);np.testing.assert_allclose(out['filtered'][-1],[.5,.5],atol=1e-14);self.assertEqual(out['counts'][0,1],0);self.assertTrue(np.isneginf(log_prob(A)[0,1]))
  with self.assertRaises(ValueError):log_forward_backward(np.array([[0.,-np.inf],[-np.inf,0.]]),A,[1.,0.])
 def test_transition_MAP_is_not_posterior_mean_or_sticky(self):
  counts=np.array([[9.,0.],[1.,4.]]);A=transition_map(counts);np.testing.assert_allclose(A,[[.95,.05],[.25,.75]])
  alpha=np.full((2,2),1.5);mode=(counts+alpha-1)/(counts+alpha-1).sum(1,keepdims=True);np.testing.assert_array_equal(A,mode);self.assertFalse(np.allclose(A,(counts+alpha)/(counts+alpha).sum(1,keepdims=True)))
 def test_duration_no_zero_floor(self):
  d=robust_duration(np.array([[1.,1e-317],[0.,1.]]));self.assertFalse(d[0]['exact_zero_exit']);self.assertTrue(d[1]['exact_zero_exit']);self.assertGreater(d[0]['log10_expected_duration'],316)
 def test_log_parameters_keep_positive_unrepresentable_exit(self):
  la=np.array([[0.,-1000.],[-1000.,0.]]);la-=logsumexp(la,axis=1,keepdims=True);p=np.exp(la);self.assertEqual(p[0,1],0);d=duration_from_log_transition(la);self.assertFalse(d[0]['exact_zero_exit_in_model']);self.assertGreater(d[0]['log10_expected_duration'],400)
  out=log_forward_backward(np.array([[0.,-1000.],[-1000.,0.]]),p,[.5,.5],log_A=la);self.assertTrue(np.isfinite(out['ll']));self.assertTrue(np.isfinite(out['log_counts']).all())

def run():
 suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(Acceptance),unittest.defaultTestLoader.loadTestsFromTestCase(CompletionTests)]);stream=io.StringIO();r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite);log=OUT/'tests';log.mkdir(exist_ok=True);i=len(list(log.glob('attempt_*.log')))+1;(log/f'attempt_{i:02d}.log').write_text(stream.getvalue(),encoding='utf-8');result={'passed':r.wasSuccessful(),'tests':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'run':i,'no_learning_updates_or_fits':True};save(log/f'attempt_{i:02d}.json',result);save(OUT/'TEST_RESULTS.json',result);print(stream.getvalue());print(json.dumps(result));assert r.wasSuccessful()
