import unittest,io,json,pathlib,inspect
import torch
import numpy as np
import pandas as pd
from scipy.special import gammaln
from src.regime_engines import StudentTHMMDiagonal
from .contracts import *
from .accounting import *
from .data import NamedTransform
from .environment import SignalEnvironment,holding_interval_calendar
from .learning import Replay,bellman_target,ContinuingSAC
from .conventional import *

def fixture_env(arm='B',training=True,chunk=2):
 dates=pd.bdate_range('2004-01-02',periods=301);signals=dates[::5];n=len(signals);r=np.zeros((len(dates),13));r[:,0]=.001;r[:,12]=-.0002;rf=np.full(len(dates),.0001);b=np.tile(np.arange(17),(n,1))*.01;x=b+1;z=np.linspace(-1,1,n)
 return SignalEnvironment(dates,r,rf,signals,b,x,z,cutoff=signals[-1],arm=arm,training=training,chunk=chunk)

class Acceptance(unittest.TestCase):
 def test_named_coordinate_rejection_and_truthful_B(self):
  idx=pd.date_range('2004-01-01',periods=10);f=pd.DataFrame(np.arange(170).reshape(10,17),index=idx,columns=FEATURES);t=NamedTransform(FEATURES).fit(f,'2004-01-10');a=t.apply(f)
  with self.assertRaises(ContractError):t.apply(f.loc[:,sorted(FEATURES)])
  self.assertEqual(B_NAMES[0],'BusEq_vol21');self.assertEqual(B_NAMES[7],'NoDur_vol21');self.assertEqual(len(OBS_NAMES),60);self.assertEqual(OBS_NAMES[46],'current_holding:NoDur')
  self.assertEqual(a.shape,(10,17))
 def test_transformation_cutoff_and_future_invariance(self):
  idx=pd.date_range('2004-01-01',periods=20);f=pd.DataFrame(np.arange(340).reshape(20,17),index=idx,columns=FEATURES);tr=f.iloc[:10];a=NamedTransform(FEATURES).fit(tr,'2004-01-10');f.iloc[10:]+=1e6;b=NamedTransform(FEATURES).fit(f.iloc[:10],'2004-01-10');np.testing.assert_array_equal(a.mean,b.mean)
  with self.assertRaises(ContractError):NamedTransform(FEATURES).fit(f,'2004-01-10')
 def test_independent_known_parameter_filter_and_prefix(self):
  m=StudentTHMMDiagonal(2);m.pi=np.array([.6,.4]);m.A=np.array([[.8,.2],[.1,.9]]);m.mu=np.array([[0.,0.],[2.,-1.]]);m.var=np.array([[1.,2.],[3.,1.]]);m.nu=np.array([5.,9.]);x=np.array([[0.,.2],[1.,-.3],[3.,2.]])
  emission=[]
  for row in x:
   emission.append([np.exp(gammaln((nu+2)/2)-gammaln(nu/2)-np.log(nu*np.pi)-.5*np.log(v).sum()-(nu+2)/2*np.log1p(np.sum((row-mu)**2/v)/nu)) for nu,v,mu in zip(m.nu,m.var,m.mu)])
  q=[];prev=None
  for e in emission:
   a=(m.pi if prev is None else prev@m.A)*e;prev=a/a.sum();q.append(prev.copy())
  np.testing.assert_allclose(m.filtered(x),q,atol=1e-14);np.testing.assert_allclose(m.filtered(x[:2]),m.filtered(x)[:2],atol=1e-14);x[2]*=100;np.testing.assert_allclose(m.filtered(x)[:2],q[:2],atol=1e-14)
 def test_independent_ordinary_closing_ledger(self):
  dates=pd.to_datetime(['2014-01-03','2014-01-06','2014-01-07','2014-01-08','2014-01-09','2014-01-10']);r=np.zeros((6,13));r[1,0]=.10;r[2,12]=.02;h=np.r_[.6,np.zeros(12),.4];w=np.r_[.2,np.zeros(11),.5,.3]
  env=SignalEnvironment(dates,r,np.zeros(6),dates[[0,5]],np.zeros((2,17)),np.zeros((2,17)),np.zeros(2),cutoff=dates[-1],training=False);obs=env.reset(initial_holdings=h);nxt,reward,term,trunc,info=env.step(holdings_to_action(w))
  pre=np.r_[.66/1.06,np.zeros(12),.4/1.06];c=.001*(abs(.2-pre[0])+.5);factor=1.06*(1-c)*1.01
  self.assertAlmostEqual(info['daily'][0]['net_return'],1.06*(1-c)-1,places=14);self.assertAlmostEqual(env.wealth,factor,places=14);expected=w*np.r_[np.ones(12),1.02,1.]/1.01;np.testing.assert_allclose(nxt[46:],expected,atol=3e-8);self.assertEqual(len(info['daily']),5);self.assertEqual(info['execution'],'2014-01-06');self.assertFalse(term);self.assertTrue(trunc)
  self.assertAlmostEqual(reward,np.log(factor)-2.5*((1.06*(1-c)-1)**2+.01**2),places=14)
 def test_holiday_boundary_cash_and_no_future_signal(self):
  dates=pd.to_datetime(['2013-05-24','2013-05-28','2013-05-29','2013-05-30','2013-05-31']);r=np.zeros((5,13));r[1,0]=.50;rf=np.full(5,.001);e=SignalEnvironment(dates,r,rf,dates[[0,4]],np.zeros((2,17)),np.zeros((2,17)),[0,0],cutoff='2013-05-31',training=False);e.reset();_,_,_,_,info=e.step(holdings_to_action(np.r_[1.,np.zeros(13)]));self.assertAlmostEqual(info['daily'][0]['gross_return'],.001);self.assertEqual(info['execution'],'2013-05-28');self.assertEqual(info['daily'][-1]['date'],'2013-05-31')
  with self.assertRaises(DataCensoring):e.step(holdings_to_action(np.r_[1.,np.zeros(13)]))
  with self.assertRaises(DataCensoring):SignalEnvironment(dates,r,rf,dates[[0,4]],np.zeros((2,17)),np.zeros((2,17)),[0,0],cutoff='2013-05-30',training=False)
  cal=holding_interval_calendar(dates,dates[[0,4]],'2013-05-31');self.assertEqual(cal[0]['new_target_first_return'],'2013-05-29');self.assertTrue(cal[0]['partial_final_interval'])
 def test_fee_hand_examples_and_signed_cash(self):
  cash=np.r_[np.zeros(13),1.];a=np.r_[1.,np.zeros(13)];b=np.r_[0.,1.,np.zeros(12)]
  for h,w,c in [(cash,a,.001),(a,a,0),(a,b,.002)]:
   post,V,row=daily_close(h,100.,np.zeros(13),0,target=w);self.assertAlmostEqual(row['fee_fraction_pretrade_wealth'],c);self.assertAlmostEqual(row['fee_dollars'],100*c);self.assertAlmostEqual(sum(row['signed_dollar_trades'])+row['fee_dollars'],0);self.assertAlmostEqual(V,100*(1-c))
  self.assertAlmostEqual(exact_dollar_comparator(cash,a),.001/1.001);self.assertAlmostEqual(exact_dollar_comparator(a,b),.002/1.001)
  mixed=np.r_[.3,np.zeros(11),.5,.2];_,_,row=daily_close(np.r_[.6,np.zeros(11),.2,.2],1.,np.zeros(13),0,target=mixed);self.assertAlmostEqual(row['fee_fraction_pretrade_wealth'],.0006)
 def test_partition_boundary_hand_ledger_and_partial_censoring(self):
  # Independent December boundary arithmetic; no invented January signal/return.
  dates=pd.to_datetime(['2013-12-27','2013-12-30','2013-12-31']);h=np.r_[.6,np.zeros(12),.4];w=np.r_[.2,np.zeros(12),.8]
  h1,v1,a=daily_close(h,100.,np.r_[.10,np.zeros(12)],0.,target=w)
  drift=.66/1.06;c=.001*(drift-.2);expected1=106*(1-c)
  h2,v2,b=daily_close(h1,v1,np.r_[.02,np.zeros(12)],0.)
  self.assertAlmostEqual(v1,expected1,places=12);self.assertAlmostEqual(v2,expected1*1.004,places=12);self.assertAlmostEqual(h2[0],.204/1.004,places=14)
  self.assertAlmostEqual((1+a['net_return'])*(1+b['net_return']),v2/100,places=14)
  with self.assertRaises(DataCensoring):SignalEnvironment(dates,np.zeros((3,13)),np.zeros(3),dates[:1],np.zeros((1,17)),np.zeros((1,17)),[0],cutoff=dates[-1],training=False)
  self.assertTrue(holding_interval_calendar(dates,dates[:1],dates[-1])[0]['partial_final_interval'])
 def test_target_retention_not_no_trade(self):
  prev=np.r_[.5,np.zeros(12),.5];h=np.r_[.6,np.zeros(12),.4];proposed=prev.copy();chosen=target_retention(proposed,prev);_,_,r=daily_close(h,1.,np.zeros(13),0,target=chosen);self.assertAlmostEqual(r['turnover_weight_distance'],.1)
  chosen=actual_no_trade(h,h);_,_,r=daily_close(h,1.,np.zeros(13),0,target=chosen);self.assertEqual(r['turnover_weight_distance'],0)
 def test_future_execution_return_cannot_change_signal_observation(self):
  a=fixture_env();b=fixture_env();b.returns[1,0]=.5;h=np.r_[.5,np.zeros(12),.5];oa=a.reset(0,h);ob=b.reset(0,h);np.testing.assert_array_equal(oa,ob);action=holdings_to_action(h);na,_,_,_,_=a.step(action);nb,_,_,_,_=b.step(action);self.assertNotEqual(a.wealth,b.wealth);np.testing.assert_array_equal(na[46:],nb[46:]) # Exact target fractions reset at close, so only wealth changes in this fixture.
 def test_continuing_bellman_and_entropy(self):
  r=torch.tensor([[1.],[1.]]);soft=torch.tensor([[100.],[100.]]);term=torch.tensor([[0.],[1.]]);valid=torch.ones((2,1),dtype=torch.bool);np.testing.assert_allclose(bellman_target(r,soft,term,gamma=.99,bootstrap_valid=valid).numpy(),[[100.],[1.]])
  self.assertAlmostEqual(float(bellman_target(r[:1],torch.tensor([[5.-.1*(-2.)]]),term[:1],gamma=.99,bootstrap_valid=valid[:1])),6.148,places=6)
  with self.assertRaises(ContractError):bellman_target(r,soft,term,gamma=.99,bootstrap_valid=torch.zeros((2,1),dtype=torch.bool))
 def test_chunk_stores_true_next_state_and_valid_censoring(self):
  e=fixture_env(chunk=2);o=e.reset(0);buf=Replay(100,1);a=np.r_[np.full(13,1/13),.5]
  for _ in range(2):
   nxt,r,t,tr,i=e.step(a);buf.add(o,a,r,nxt,t,tr,bootstrap_valid=i['bootstrap_valid'],status=i['status']);o=nxt
  self.assertTrue(tr);self.assertFalse(t);saved=buf.rows[-1][3].copy();e.reset(1);np.testing.assert_array_equal(buf.rows[-1][3],saved);self.assertFalse(np.array_equal(saved,e.obs()))
  with self.assertRaises(ContractError):buf.add(o,a,1,np.zeros(60),False,True,bootstrap_valid=False,status='chunk_end')
 def test_cross_arm_inputs_state_streams_teacher_and_ensemble(self):
  envs=[fixture_env(arm) for arm in ARMS];obs=[e.reset(0,np.r_[np.zeros(13),1.]) for e in envs]
  for o in obs:np.testing.assert_array_equal(o[:17],obs[0][:17]);np.testing.assert_array_equal(o[46:],obs[0][46:]);np.testing.assert_array_equal(o[34:45],np.zeros(11))
  np.testing.assert_array_equal(obs[2][17:34],obs[3][17:34]);self.assertEqual(obs[0][45],0);self.assertEqual(obs[2][45],0);self.assertTrue(np.any(obs[2][17:34]));self.assertTrue(all(e.stream_seeds==envs[0].stream_seeds for e in envs))
  with self.assertRaises(ContractError):teacher_input_adapter(np.zeros(17),np.zeros(17),0,obs[0][46:],'B',schema='old')
  np.testing.assert_array_equal(teacher_input_adapter(envs[3].b[0],envs[3].x[0],envs[3].z[0],envs[3].h,'BXz',schema=SCHEMA),obs[3]);a=[np.r_[np.full(13,1/13),e] for e in [.2,.8]];self.assertAlmostEqual(ensemble_target(a)[-1],.5)
 def test_conventional_interface_covariance_means_and_failure(self):
  means=np.array([[0.,0.],[2.,0.]]);covs=np.array([np.eye(2),np.eye(2)*3]);mean,cov=covariance_mixture([.75,.25],means,covs);np.testing.assert_allclose(mean,[.5,0]);np.testing.assert_allclose(cov,[[2.25,0],[0,1.5]])
  np.testing.assert_allclose(capped_gmv_fixture(np.diag([1.,4.]),[1,1]),[.8,.2],atol=1e-6);c1=fixture_covariance(np.eye(2),means,covs,.25,.25,'C1');cm=fixture_covariance(np.eye(2),means,covs,.8,.25,'Cmean');np.testing.assert_array_equal(c1,cm)
  with self.assertRaises(PendingScientificDecision):scientific_conventional_entry()
  with self.assertRaises(ContractError):validate_training_holding_rows(['2013-12-27'],['2013-12-31'],['2014-01-06'],'2013-12-31')
  self.assertIs(rl_daily_accounting,passive_daily_accounting);self.assertIs(conventional_daily_accounting,ensemble_daily_accounting)
 def test_errors_not_catastrophic_reward_samples(self):
  e=fixture_env();e.reset(0);e.returns[1,0]=np.nan
  with self.assertRaises(InvalidData):e.step(np.r_[np.full(13,1/13),.5])
  with self.assertRaises(Insolvency):daily_close(np.r_[1.,np.zeros(13)],1.,np.full(13,-1.),0)
  with self.assertRaises(ContractError):require_legacy({'schema':'old'})
 def test_float32_actor_roundoff_does_not_break_dollar_financing(self):
  action=np.r_[np.full(13,np.float32(1/13)),np.float32(.567)].astype(np.float32);target=action_to_holdings(action);self.assertAlmostEqual(target.sum(),1.,places=15)
  _,_,row=daily_close(np.r_[np.full(13,.5/13),.5],1.,np.full(13,.002),.0001,target=target);self.assertLess(abs(row['financing_residual']),1e-14)
 def test_untrained_checkpoint_contract_and_resume(self):
  # Deterministic adapter/serialization fixture: zero environment steps and zero gradient updates.
  e=fixture_env();obs=e.reset(0);agent=ContinuingSAC(11,capacity=2,device='cpu');identity={'fixture':'untrained-no-learning','arm':'B'};s=agent.checkpoint(e,obs,identity);buf=io.BytesIO();torch.save(s,buf);buf.seek(0);loaded=torch.load(buf,map_location='cpu',weights_only=False);expected=agent.act(obs);restored=agent.restore(loaded,e,identity,allow_engineering=True);np.testing.assert_array_equal(restored,obs);np.testing.assert_array_equal(agent.act(obs),expected);self.assertEqual(agent.updates,0)
  with self.assertRaises(ContractError):agent.restore({'schema':'old'},e,identity,allow_engineering=True)
  with self.assertRaises(ContractError):agent.restore(loaded,e,identity,allow_engineering=False)
  with self.assertRaises(ContractError):agent.restore(loaded,e,{'fixture':'different'},allow_engineering=True)
 def test_partial_week_is_not_invented_and_numeric_diagnostics_serializable(self):
  import math
  from .verification import clean
  result=clean({'duration':[float('inf')],'association':float('nan')});self.assertIsNone(result['duration'][0]);self.assertIsNone(result['association']);json.dumps(result,allow_nan=False)
  d=pd.to_datetime(['2013-12-27','2013-12-30','2013-12-31']);cal=holding_interval_calendar(d,d[:1],'2013-12-31');self.assertEqual(cal[0]['new_target_first_return'],'2013-12-31');self.assertTrue(cal[0]['partial_final_interval'])

def require_legacy(s):
 if s.get('schema')!=SCHEMA:raise ContractError('legacy rejected')

def run(out):
 out=pathlib.Path(out);buf=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromTestCase(Acceptance);r=unittest.TextTestRunner(stream=buf,verbosity=2).run(suite);(out/'acceptance_tests.log').write_text(buf.getvalue(),encoding='utf-8');record={'passed':r.wasSuccessful(),'tests_run':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'independent_hand_examples':True,'no_policy_training':True};(out/'ACCEPTANCE_TESTS.json').write_text(json.dumps(record,indent=2),encoding='utf-8');print(buf.getvalue());print(json.dumps(record))
 if not r.wasSuccessful():raise RuntimeError('Acceptance failed; fitting/smoke disabled')
