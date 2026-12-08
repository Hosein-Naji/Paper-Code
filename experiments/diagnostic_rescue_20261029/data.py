"""Frozen transforms/HMM; no estimation using deployment observations."""
import copy
import torch
import numpy as np
import pandas as pd
from scipy.special import logsumexp, expit
from .common import *
from experiments.foundation_revision_20261024.contracts import observation,FEATURES,B_NAMES
from experiments.rl_calibration_20261026.environment import SignalEnvironment
from experiments.foundation_completion_20261024.hmm import emissions

def obs(b,x,z,h,arm,design='legacy',delta=0.):
    actual={'Bp':'Bz','BXp':'BXz'}.get(arm,arm)
    o=observation(b,x,z,h,actual)
    if design in ('D1','D4'):
        o[17:34]=0.
        use=CLEAN if actual in ('BX','BXz') else SHARED
        # Keep original coordinate meanings; common features occupy their
        # original X slots, not a colliding repack of overlapping features.
        o[np.array(use)+17]=np.asarray(x)[list(use)]
    return o

class Env(SignalEnvironment):
    def __init__(self,*args,design='D1',**kw): self.design=design;super().__init__(*args,**kw)
    def obs(self): return obs(self.b[self.ptr],self.x[self.ptr],self.z[self.ptr],self.h,self.arm,self.design)
    def step(self,action):
        origin=self.ptr
        result=super().step(action)
        if self.design not in ('D3','D4'): return result
        nxt,_,term,trunc,info=result
        positions={str(d.date()):i for i,d in enumerate(self.dates)} if not hasattr(self,'_rf_map') else None
        if positions is not None: self._rf_map={k:self.rf[v] for k,v in positions.items()}
        excess=np.array([r['net_return']-self._rf_map[r['date']] for r in info['daily']])
        reward=float((excess-2.5*np.minimum(excess,0)**2).sum())
        return nxt,reward,term,trunc,info

class Panel:
    def __init__(self,design='legacy',old=False):
        p=OUT/'cache'
        self.dates=pd.DatetimeIndex(pd.read_parquet(p/'signals.parquet').signal)
        data=dict(np.load(p/('old_arrays.npz' if old else 'arrays.npz')))
        self.B=data['B'];self.X=data['X'];self.z=data['z'];self.p_high=data['p_high']
        if design in ('D2','D4'):
            smooth=dict(np.load(p/'smooth.npz'));self.z=smooth['z'];self.p_high=smooth['p_high']
        self.u=pd.read_parquet(p/'risky.parquet');self.f=pd.read_parquet(p/'factors.parquet')
        self.train=np.asarray(self.dates<=pd.Timestamp('2013-12-31' if old else '2019-12-31'))
        self.valid=np.asarray(self.dates>=pd.Timestamp('2020-01-01'))
        self.design=design;self.old=old
        self.signature=digest(dict(cache=read(p/'MANIFEST.json'),design=design,old=old))
    def environment(self,arm,seed,chunk=52):
        cutoff='2013-12-31' if self.old else '2019-12-31'
        u=self.u.loc[:cutoff];f=self.f.loc[u.index]
        z=self.z.copy()
        if arm in ('Bp','BXp'): z=placebo(z,self.train,seed)
        return Env(u.index,u.to_numpy(),f.risk_free_return.to_numpy(),self.dates[self.train],self.B[self.train],self.X[self.train],z[self.train],
            cutoff=cutoff,arm={'Bp':'Bz','BXp':'BXz'}.get(arm,arm),seed=seed,training=True,chunk=chunk,design=self.design)
    def for_arm(self,arm,seed):
        p=copy.copy(self)
        if arm in ('Bp','BXp'): p.z=placebo(self.z,self.train,seed)
        return p

def placebo(z,train,seed):
    from experiments.final_pre_campaign_20261027.inference import surrogate
    return surrogate(z[train],len(z),seed)[0]

def forward(X,model,tau=1.):
    E=emissions(X,model['mu'],model['var'],model['nu'])[0]/tau
    lp=np.asarray(model['log_pi']).copy();out=np.empty((len(X),2))
    for i,row in enumerate(E):
        lp=(lp if i==0 else logsumexp(lp[:,None]+model['log_A'],axis=0))+row
        lp-=logsumexp(lp);out[i]=np.exp(lp)
    return out[:,1]

def prepare_cache():
    p=OUT/'cache';p.mkdir(parents=True,exist_ok=True)
    if (p/'MANIFEST.json').exists():
        for n,h in read(p/'MANIFEST.json')['files'].items():
            if sha(p/n)!=h: raise ValueError('Cached panel changed: '+n)
        return
    from experiments.final_study_20261028.final_data import FinalPanel
    from experiments.rl_calibration_20261026.environment import Panel as OldPanel
    from experiments.rl_development_20261024.common import MODEL,F4
    full=FinalPanel(deploy=True);old=OldPanel()
    # These constructors only read; the full panel recomputes features and
    # continues the frozen forward filter, without any fit or source fetch.
    full.u.to_parquet(p/'risky.parquet');full.f.to_parquet(p/'factors.parquet')
    pd.DataFrame(dict(signal=full.dates)).to_parquet(p/'signals.parquet',index=False)
    np.savez(p/'arrays.npz',B=full.B,X=full.X,z=full.z,p_high=full.p_high)
    rawb=pd.read_parquet(F4/'data/C2004/weekly_B.parquet')
    # Extended B uses the same raw feature formula on the full returns.
    from experiments.final_methodology_run.data_stage1 import raw_features,weekly_last
    # Original B raw values can be inverted only within winsor support;
    # recompute price-only B exactly rather than undo final winsorization.
    macro=pd.DataFrame(0.,index=full.u.index,columns=['VIXCLS','BAA10Y','T10Y2Y'])
    _,b,_=raw_features(dict(u1=full.u,factors=full.f,macro=macro));b=weekly_last(b).reindex(full.dates).loc[:,list(B_NAMES)]
    def transform(frame,label):
        t=dict(np.load(F4/f'hmm/C2004_D2_baseline_seed11/{label}_transform.npz'))
        assert tuple(t['feature_order'])==tuple(FEATURES if label=='X' else B_NAMES)
        return (np.clip(frame.to_numpy(),t['lower'],t['upper'])-t['mean'])/t['scale']
    oldX=transform(full.raw_x,'X');oldB=transform(b,'B');m=dict(np.load(MODEL/'model.npz'))
    oldp=forward(oldX,m);tr=np.asarray(full.dates<='2013-12-31')
    # Align every original historical row, not just training means.
    ix=full.dates.get_indexer(old.dates)
    np.testing.assert_allclose(oldX[ix],old.X,atol=1e-12,rtol=0)
    np.testing.assert_allclose(oldB[ix],old.B,atol=1e-12,rtol=0)
    np.testing.assert_allclose(oldp[ix],old.path.p_high,atol=1e-12,rtol=0)
    oldz=(oldp-oldp[tr].mean())/oldp[tr].std(ddof=0)
    np.savez(p/'old_arrays.npz',B=oldB,X=oldX,z=oldz,p_high=oldp)
    model=dict(np.load(PRE/'final_hmm/model.npz'));smooth=forward(full.X,model,4.)
    z=(smooth-smooth[full.train].mean())/smooth[full.train].std(ddof=0)
    np.savez(p/'smooth.npz',p_high=smooth,z=z)
    checkp=forward(full.X,model)
    np.testing.assert_allclose(checkp,full.p_high,atol=1e-12,rtol=0)
    files={f.name:sha(f) for f in p.iterdir() if f.is_file()}
    save(p/'MANIFEST.json',dict(files=files,train_signals=int(full.train.sum()),test_signals=int(full.valid.sum()),
        old_training_signals=int(tr.sum()),old_model=sha(MODEL/'model.npz'),final_model=sha(PRE/'final_hmm/model.npz'),
        no_fitting=True,old_transforms_and_forward_validated=True,utc=utc()))
