import unittest,io,copy,tempfile
import torch
import numpy as np,pandas as pd
from .common import *
from .agent import Agent,Replay,checkpoint,load_checkpoint,tensor_hash
from .data import Panel
from .teacher import target_definition,clone_inputs
from .evaluate import evaluate,metrics,weekly_frame
from .runner import make_identity,new_loop
from .preflight import equal
from experiments.foundation_revision_20261024.accounting import action_to_holdings

class Targeted(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.panel=Panel()
 def test_accepted_MAP_inputs_not_smoke_model(self):
  r=self.panel.verify();self.assertTrue(r['passed']);self.assertFalse(r['old_unregularized_beliefs_used']);self.assertEqual(r['training_weeks'],495);self.assertEqual(r['training_transitions'],494);self.assertEqual(r['complete52_starts'],443)
 def test_action_vs_holdings_and_invalid(self):
  action=np.r_[np.full(13,1/13),.8].astype(np.float32);original=action.copy();hold=action_to_holdings(action);np.testing.assert_array_equal(original,action);self.assertAlmostEqual(hold[-1],.2,places=7);self.assertFalse(np.array_equal(hold,action))
  for bad in [np.r_[np.full(13,.1),.8],np.r_[np.full(13,1/13),1.2],np.full(14,np.nan)]:
   with self.assertRaises(ValueError):action_to_holdings(bad)
 def test_teacher_static_excess_target_and_correct_holdings(self):
  t=target_definition();self.assertEqual(t['intervals'],494);self.assertEqual(t['last_return_end'],'2013-12-30');self.assertFalse(t['uses_regime_or_validation_labels']);self.assertAlmostEqual(sum(t['exact_portfolio']),1);self.assertLess(t['endpoint_clipping_L1'],.003)
  x,dates=clone_inputs(self.panel);self.assertEqual(x.shape,(1482,60));np.testing.assert_allclose(x[:,46:].sum(1),1,atol=1e-7);self.assertTrue((x[:,46:]>=0).all());self.assertTrue((x[:,17:46]==0).all());self.assertLessEqual(str(dates.max().date()),'2013-12-31')
 def test_neutral_trainable_actor_critics_not_action_columns(self):
  a=Agent(11,engineering_config());b=Agent(11,engineering_config());equal(a.state(),b.state());self.assertTrue(a.actor.trunk[0].weight.requires_grad);self.assertEqual(torch.count_nonzero(a.actor.trunk[0].weight[:,17:46]),0);self.assertEqual(torch.count_nonzero(a.q1.net[0][0].weight[:,17:46]),0);self.assertGreater(torch.count_nonzero(a.q1.net[0][0].weight[:,60:74]),0)
 def test_plain_replay_roundtrip_and_capacity(self):
  r=Replay(7,11);o=self.panel.environment('B',11).reset();action=np.r_[np.full(13,1/13),.5]
  for i in range(11):r.add(o,action,float(i),o,False,i%3==0,True)
  s=r.state();new=Replay(7,23);new.restore(s);equal(r.state(),new.state());equal(r.sample(256),new.sample(256));self.assertEqual(r.ptr,4)
  with self.assertRaises(ValueError):r.add(o,action,0,np.zeros(60),False,True,False)
 def test_checkpoint_origin_identity_cannot_flip_engineering_flag(self):
  cfg=engineering_config();a=Agent(11,cfg);env=self.panel.environment('B',11);o=env.reset();ident=make_identity(self.panel,{'job_id':'fixture','recipe':'RANDOM','seed':11,'arm':'B'},cfg,'engineering_preflight')
  with tempfile.TemporaryDirectory(dir=OUT) as directory:
   file=pathlib.Path(directory)/'state.pt';checkpoint(file,ident,a,env,o,new_loop(),'engineering_preflight');state=torch.load(file,map_location='cpu',weights_only=False);self.assertIsInstance(state['agent']['replay'],dict);state['engineering_only']=False;torch.save(state,file)
   with self.assertRaises(ValueError):load_checkpoint(file,ident,a,env,'user_pilot_development')
 def test_evaluator_opening_closing_ownership_and_rng(self):
  a=Agent(11,engineering_config());before=copy.deepcopy(a.state());torchstate=torch.get_rng_state().clone();daily,weekly,m=evaluate(self.panel,a.actor.state_dict(),'B',full=False);equal(before,a.state());equal(torchstate,torch.get_rng_state());dates=pd.DatetimeIndex(daily.date);self.assertEqual(str(dates[0].date()),'2014-01-02');self.assertAlmostEqual(daily.net_return.iloc[0],daily.RF.iloc[0],places=14);self.assertTrue(daily.executed_order[dates.get_loc('2014-01-06')]);self.assertAlmostEqual(daily.gross_return[dates.get_loc('2014-01-06')],daily.RF[dates.get_loc('2014-01-06')],places=14);self.assertFalse(weekly.complete_primary_week.iloc[0]);self.assertLessEqual(dates.max(),pd.Timestamp('2018-12-31'))
  for start,end in [('2014-01-01','2019-01-01'),('2020-01-01','2026-06-30')]:
   with self.assertRaises(ValueError):evaluate(self.panel,a.actor.state_dict(),'B',start=start,end=end)
 def test_primary_weekly_metric_hand_calculation_undefined_cash(self):
  daily=pd.DataFrame({'date':pd.bdate_range('2014-01-06',periods=10),'net_return':np.r_[np.full(5,.01),np.full(5,.02)],'RF':np.full(10,.001),'wealth':np.cumprod(1+np.r_[np.full(5,.01),np.full(5,.02)]),'gross_return':np.r_[np.full(5,.01),np.full(5,.02)],'turnover_weight_distance':0.,'fee_fraction_pretrade_wealth':0.,'fee_dollars':0.,'risky_exposure':1.,'cash_weight':0.});calendar=pd.bdate_range('2014-01-06',periods=15);w=weekly_frame(daily,calendar);expected=np.array([1.01**5-1.001**5,1.02**5-1.001**5]);np.testing.assert_allclose(w.excess_return,expected,atol=1e-14);m=metrics(daily,w);self.assertAlmostEqual(m['weekly_excess_Sharpe_sqrt52'],expected.mean()/expected.std(ddof=1)*np.sqrt(52),places=11)
  cash=daily.copy();cash.net_return=cash.RF;cash.gross_return=cash.RF;cash.wealth=np.cumprod(1+cash.RF);cw=weekly_frame(cash,calendar);self.assertIsNone(metrics(cash,cw)['weekly_excess_Sharpe_sqrt52'])
 def test_registry_fixed_matrix_and_no_legacy_budget(self):
  registry=jobs();self.assertEqual(len(registry),16);self.assertEqual(sum(j['max_updates'] for j in registry),800000);self.assertEqual({j['seed'] for j in registry},{11,23});self.assertEqual(Config().max_updates,50000);self.assertEqual(Config().warmup,5000);self.assertLess(Config().gamma,1)
 def test_subprocess_continuation_has_canonical_module_name(self):
  text=(CODE/'preflight.py').read_text(encoding='utf-8');self.assertIn("'experiments.rl_development_20261024.preflight','continuation'",text);self.assertNotIn("'-m',__name__,'continuation'",text)
 def test_closing_partial_dec31_executes_without_2019_return(self):
  p=copy.copy(self.panel);p.u=self.panel.u.loc['2018-12-24':'2018-12-31'];p.f=self.panel.f.loc[p.u.index];a=Agent(11,engineering_config());daily,weekly,m=evaluate(p,a.actor.state_dict(),'B',full=False);self.assertEqual(str(daily.date.iloc[-1].date()),'2018-12-31');self.assertTrue(daily.executed_order.iloc[-1]);self.assertAlmostEqual(daily.gross_return.iloc[-1],daily.RF.iloc[-1],places=14);self.assertFalse(weekly.complete_primary_week.iloc[-1]);self.assertAlmostEqual(daily.net_return.iloc[-1],(1+daily.RF.iloc[-1])*(1-daily.fee_fraction_pretrade_wealth.iloc[-1])-1,places=14)
 def test_user_queue_validates_teachers_before_first_job_and_strict_warmup(self):
  text=(CODE/'runner.py').read_text(encoding='utf-8');self.assertIn("if loop['transitions']>config.warmup",text);self.assertLess(text.index('for seed in SEEDS:'),text.index("for job in read(OUT/'PILOT_REGISTRY.json')"));self.assertIn("config.dictionary()!=Config().dictionary()",text)
 def test_independent_saved_metric_readback_and_failed_queue_guard(self):
  from .verification import verify_daily_metrics
  for cp in [0,2]:
   d=OUT/'preflight/attempt_10_dispatcher/jobs/tiny_engineering_dispatch/validation'/f'update_{cp:06d}'
   if d.exists():self.assertTrue(verify_daily_metrics(d/'daily_path.parquet',d/'METRICS.json',self.panel.u.index)['passed'])
  text=(CODE/'runner.py').read_text(encoding='utf-8');self.assertIn("if status['status']=='FAILED':raise",text);self.assertIn('INDEPENDENT_METRICS.json',text)

def run():
 stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Targeted));folder=OUT/'tests';folder.mkdir(parents=True,exist_ok=True);number=len(list(folder.glob('attempt_*.json')))+1;record={'passed':result.wasSuccessful(),'tests':result.testsRun,'errors':len(result.errors),'failures':len(result.failures),'attempt':number,'physical_SAC_updates':0,'environment_transitions':0,'small_evaluator_paths':2};(folder/f'attempt_{number:02d}.log').write_text(stream.getvalue(),encoding='utf-8');save(folder/f'attempt_{number:02d}.json',record);save(OUT/'TEST_RESULTS.json',record);print(stream.getvalue());print(json.dumps(record));assert result.wasSuccessful()
