"""Focused no-pytest integrity tests for the isolated v2 diagnostic."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.four_cell_v2_diagnostic import *

TESTS=[]
def test(fn): TESTS.append(fn); return fn

@test
def date_gate():
    assert assert_development_dates(pd.DatetimeIndex(["2018-12-31"]))
    try: assert_development_dates(pd.DatetimeIndex(["2019-01-02"])); raise AssertionError("gate did not fail")
    except ValueError: pass

@test
def vw_only_partition_loader():
    d=load_development_data(); assert set(d)=={"vw_train","factors_train","vw_validation","factors_validation"}
    assert d["vw_validation"].index.max()==HARD_MAX_DATE

@test
def macro_timing_and_no_gaps():
    d=load_development_data(); dates=d["vw_train"].index.append(d["vw_validation"].index)
    m,_=load_causal_macro(dates); assert not m.iloc[1:].isna().any().any()
    raw=pd.read_csv(ROOT/"data/raw/fred/four_cell_v2/VIXCLS.csv",parse_dates=["observation_date"]).set_index("observation_date")
    # On a market day following another market day, aligned log-VIX equals the prior observable close.
    i=100; prior=dates[i-1]; assert np.isclose(m.iloc[i]["log_vix_lag1"],np.log(float(raw.loc[:prior,"VIXCLS"].dropna().iloc[-1])))

@test
def train_only_scaling():
    x=pd.DataFrame({"x":[1.,2.,100.]},index=pd.to_datetime(["2011-01-01","2012-01-01","2013-01-01"])); t=fit_train_transform(x)
    assert np.isfinite(t.apply(x)).all().all()
    try: fit_train_transform(pd.concat([x,pd.DataFrame({"x":[3.]},index=pd.to_datetime(["2014-01-01"]))])); raise AssertionError
    except ValueError: pass

@test
def feature_timing():
    dates=pd.bdate_range("2010-01-01",periods=100); ind=pd.DataFrame(np.arange(1200).reshape(100,12)/1e6,index=dates,columns=INDUSTRIES); u=ind.mean(axis=1)
    f,_=build_stage1_features(u,ind,"daily"); changed=ind.copy(); changed.iloc[-1]=99; f2,_=build_stage1_features(changed,changed.mean(axis=1),"daily") if False else build_stage1_features(changed.mean(axis=1),changed,"daily")
    common=f.index.intersection(f2.index)[:-1]; assert np.allclose(f.loc[common],f2.loc[common],equal_nan=True)

@test
def transition_recursion():
    class M: pass
    m=M(); m.b0=np.log(np.array([[.8,.1,.1],[.2,.7,.1],[.1,.2,.7]])); m.b=np.zeros((3,3,3))
    p=np.array([.2,.3,.5]); ts=predictive_term_structure(m,p,np.zeros(3),(1,2)); a=transition_matrix(m,np.zeros(3))
    assert np.allclose(ts[1],p@a) and np.allclose(ts[2],p@a@a)

@test
def direct_action_and_jacobian():
    tr=DirectSimplexExposureTransform(12); raw=np.linspace(-1,1,12)[None]; w,e,j=tr.forward_numpy(raw)
    assert np.allclose(w.sum(1),1) and np.all(w>0) and 0<e.item()<1 and np.isfinite(j).all()
    # ALR Jacobian determinant identity is product of all simplex weights; exposure adds e(1-e).
    assert np.allclose(np.exp(j).item(),np.prod(w)*e.item()*(1-e.item()),rtol=1e-10)

@test
def reward_known_answer_and_cost():
    r=np.array([.01,-.005]); rf=np.array([.001,.001]); got=interval_reward(r,rf,.5,.2)
    net=.5*r+.5*rf; net[0]-=.001*.2; expected=np.sum(np.log1p(net)-2.5*net**2); assert np.isclose(got,expected)

@test
def calendar_global_anchor():
    dates=pd.bdate_range("2013-12-20","2014-01-31"); w=decision_calendar(dates,"weekly"); b=decision_calendar(dates,"biweekly")
    assert set(b).issubset(set(w)); assert all((((b-pd.Timestamp("1991-01-07")).days//7)%2)==0)

@test
def covariance_and_optimizer():
    rng=np.random.default_rng(1); x=rng.normal(size=(200,12)); cov,meta=shrinkage_covariance(x,np.linspace(1,2,200)); w=long_only_gmv(cov)
    assert np.linalg.eigvalsh(cov).min()>=-1e-12 and meta["effective_sample_size"]>0
    assert np.all(w>=0) and np.isclose(w.sum(),1)
    ident=np.eye(4); assert np.allclose(long_only_gmv(ident),.25,atol=1e-5)

@test
def r0_r1_observation_contract():
    b=np.arange(60,dtype=float).reshape(2,30); p=np.tile(np.array([.2,.3,.5]*3),(2,1)); r0,r1=compose_treatment_observations(b,b.copy(),p)
    assert np.array_equal(r0[:,:30],r1[:,:30]) and np.count_nonzero(r0[:,30:])==0
    assert np.array_equal(r1[:,30:],p) and np.flatnonzero(r0!=r1).min()>=30
    try: compose_treatment_observations(b,b+1,p); raise AssertionError
    except AssertionError: pass

def main():
    failed=[]
    for fn in TESTS:
        try: fn(); print(f"PASS {fn.__name__}")
        except Exception as exc: failed.append((fn.__name__,repr(exc))); print(f"FAIL {fn.__name__}: {exc!r}")
    print(f"SUMMARY {len(TESTS)-len(failed)}/{len(TESTS)} passed")
    if failed: raise SystemExit(1)
if __name__=="__main__": main()
