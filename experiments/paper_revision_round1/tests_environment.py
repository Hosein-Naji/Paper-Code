import unittest
import numpy as np
import pandas as pd
from .environment import RevisionEnv
from experiments.final_methodology_run.panel_env import PortfolioEnv, ensemble_actions, action_to_effective

def panel_fixture():
    n=120; dates=pd.bdate_range('2012-01-02',periods=n)
    return dict(dates=dates,returns=np.full((n,13),.01),rf=np.full(n,.001),starts=np.arange(0,n,2),ends=np.arange(2,n+1,2),B=np.ones((60,17),np.float32),X=np.full((60,17),2.,np.float32),z=np.ones((60,1),np.float32),z_raw=np.ones(60),partitions={'training':np.arange(60),'validation':np.arange(60),'test':np.arange(60)},signals=dates[::2],executions=dates[::2])

class Contracts(unittest.TestCase):
    def test_original_t0_numerical_path_and_reset(self):
        p=panel_fixture(); old=PortfolioEnv(p,'R0',11); new=RevisionEnv(p,'R0',11)
        np.testing.assert_array_equal(old.reset(start=0),new.reset(start=0))
        rng=np.random.default_rng(77)
        for i in range(52):
            a=np.r_[rng.dirichlet(np.ones(13)),rng.uniform()]
            o,r,t,tr,info=old.step(a); no,nr,nt,ntr,ni=new.step(a)
            np.testing.assert_array_equal(o,no); self.assertEqual(r,nr); self.assertEqual((t,tr),(nt,ntr))
            for k in ('gross','net','pretrade','target','daily_weights'): np.testing.assert_array_equal(info[k],ni[k])
        self.assertTrue(tr); self.assertFalse(t); self.assertTrue(np.count_nonzero(o))

    def test_information_channels(self):
        p=panel_fixture()
        for cell in ('R0','R1','RX0','RX1'):
            o=RevisionEnv(p,cell,11,'test').reset()
            np.testing.assert_array_equal(o[:17],p['B'][0]); np.testing.assert_array_equal(o[34:45],0)
            np.testing.assert_array_equal(o[17:34],2 if cell.startswith('RX') else 0)
            self.assertEqual(o[45],int(cell in ('R1','RX1')))

    def test_t1_old_first_return_and_cost_at_close(self):
        p=panel_fixture(); env=RevisionEnv(p,'R0',11,'test',clock='T1'); env.reset()
        a=np.r_[np.full(13,1/13),1.]; _,reward,_,_,i=env.step(a)
        self.assertAlmostEqual(i['gross'][0],.001); self.assertAlmostEqual(i['net'][0],(1.001*.999)-1)
        self.assertAlmostEqual(i['gross'][1],.01); self.assertAlmostEqual(i['cost'],.001)
        self.assertAlmostEqual(i['pretrade'][-1],1.); self.assertAlmostEqual(i['target'][-1],0.)
        self.assertAlmostEqual(reward,np.log1p(i['net']).sum()-2.5*np.square(i['net']).sum())

    def test_t1_drifted_pretrade_interior_and_final(self):
        p=panel_fixture(); p['returns'][:,0]=.10
        env=RevisionEnv(p,'R0',11,'test',clock='T1'); env.reset()
        a=np.r_[np.full(13,1/13),.8]; env.step(a); prior=env.holdings.copy()
        _,_,_,_,i=env.step(a); g=prior[:13]@p['returns'][2]+prior[-1]*p['rf'][2]
        drift=np.r_[prior[:13]*(1+p['returns'][2])/(1+g),prior[-1]*(1+p['rf'][2])/(1+g)]
        np.testing.assert_allclose(i['pretrade'],drift,atol=1e-15)
        self.assertAlmostEqual(i['cost'],.001*np.abs(i['target'][:13]-drift[:13]).sum())
        # A last one-day partial interval earns old holdings and still charges closing allocation cost.
        p['ends'][-1]=p['starts'][-1]+1; env.reset(start=59); _,_,terminated,_,last=env.step(a)
        self.assertTrue(terminated); self.assertEqual(len(last['net']),1); self.assertAlmostEqual(last['net'][0],(1.001*.9992)-1)

    def test_ensemble_previous_executed_action(self):
        p=panel_fixture(); env=RevisionEnv(p,'R1',11,'test'); env.reset()
        acts=[np.r_[np.eye(13)[0],.2],np.r_[np.eye(13)[1],.8],np.r_[np.eye(13)[2],.5]]
        a=ensemble_actions(acts); o,_,_,_,i=env.step(a)
        np.testing.assert_allclose(o[46:],a,atol=3e-8)
        np.testing.assert_allclose(i['target'],np.mean([action_to_effective(x) for x in acts],axis=0),atol=1e-15)
        self.assertAlmostEqual(i['cost'],.0005)

if __name__=='__main__':unittest.main()
