"""Predeployment export. Reads exclusively existing <=2019 fitted objects."""
import torch
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from .common import *
from experiments.foundation_completion_20261024.conventional import holding_returns,weighted_moments,solve_gmv

def export():
    dest=OUT/'inputs';dest.mkdir(parents=True,exist_ok=True)
    fit=PARENT/'final_hmm'
    u=pd.read_parquet(fit/'daily_risky_training.parquet');f=pd.read_parquet(fit/'daily_factors_training.parquet')
    path=pd.read_parquet(fit/'training_signals.parquet');dates=pd.DatetimeIndex(path.signal_date)
    assert u.index.max()<=pd.Timestamp('2019-12-31') and f.index.max()<=pd.Timestamp('2019-12-31') and dates.max()<=pd.Timestamp('2019-12-31')
    calendar,Y,_=holding_returns(u,f.risk_free_return,dates)
    p=pd.Series(path.p_high.to_numpy(),index=dates);weights=p.loc[pd.DatetimeIndex(calendar.signal)].to_numpy()
    means,covs,pooled,support=weighted_moments(Y,weights);cal=[]
    for s in dates:
        eligible=np.flatnonzero((calendar.return_end<=s).to_numpy())[-52:]
        if len(eligible)<52:continue
        C=LedoitWolf().fit(Y[eligible]).covariance_;shape,res=solve_gmv(C,np.ones(13))
        cal.append(dict(signal=s,last_observed_interval_end=calendar.iloc[eligible[-1]].return_end,
            interval_count=52,matched_C0_forecast_vol=float(np.sqrt(shape@C@shape)),**res))
    target=float(np.median([r['matched_C0_forecast_vol'] for r in cal]));restart=read(fit/'FORWARD_RESTART.json')
    obj=dict(means=means,covs=covs,pooled=pooled,support=support,pbar=float(weights.mean()),target=target,
        target_annualized_sqrt52=target*np.sqrt(52),training_intervals=len(Y),calibration_count=len(cal),
        source_model_sha256=sha(fit/'model.npz'),source_files={p.name:sha(p) for p in [fit/'training_signals.parquet',fit/'daily_risky_training.parquet',fit/'daily_factors_training.parquet']},
        definition='prospective execution-to-execution excess returns, completed interval only; centered state .75 + pooled LW .25',
        solver=dict(method='SLSQP',ftol=1e-12,maxiter=1500,primal=1e-8,KKT_scaled=1e-4,scale='mean covariance diagonal'),
        caps=np.ones(13),restricted_caps=np.r_[np.full(12,.2),1.],inner_weight=.25,outer_weights=[.1,.25,.5],primary_outer_weight=.25,target_retention_strict_L1=.02)
    group=dict(p_mean=float(p.mean()),p_scale=float(p.std(ddof=0)),p_terciles=np.quantile(p,[1/3,2/3]),
        z_terciles=(np.quantile(p,[1/3,2/3])-restart['z_mean'])/restart['z_scale'],binary_cutoff=.5,
        boundary_rules='low <=q1, middle >q1 and <=q2, high >q2; binary <=.5 versus >.5',
        sleeves=list(u.columns),defensive_sleeves=['NoDur','Utils','Hlth'],training_signals=len(p))
    expected=read(ROOT/'revision_roadmap/reviews/WO009_LOCK_EVIDENCE_20261028/TRAINING_ONLY_CONVENTIONAL_READBACK.json');diff={}
    for name,actual,key,tol in [('target',target,'target_per_interval',1e-10),('pbar',weights.mean(),'pbar_conventional_interval_origins',1e-12),
        ('p_mean',p.mean(),'p_mean_all_training_signals',1e-12),('p_scale',p.std(ddof=0),'training_z_scale',1e-12),
        ('p_terciles',group['p_terciles'],'p_terciles_training_linear',1e-12),('z_terciles',group['z_terciles'],'z_terciles_training_linear',1e-12),
        ('means',means,'state_moment_means',1e-12),('covs',covs,'state_covariances',1e-12),('pooled',pooled,'pooled_covariance',1e-12)]:
        wanted=np.asarray(expected[key]);actual=np.asarray(actual);diff[name]=float(np.max(abs(actual-wanted)))
        np.testing.assert_allclose(actual,wanted,atol=tol,rtol=1e-8 if name in ('means','covs','pooled') else 0)
    assert len(Y)==807 and len(cal)==755 and obj['source_model_sha256']==HMM_HASH
    immutable_json(dest/'CONVENTIONAL.json',obj);immutable_json(dest/'GROUPING.json',group)
    csv_save(dest/'CONVENTIONAL_INTERVALS.csv',calendar);csv_save(dest/'TRAINING_C0_RISK_ROWS.csv',pd.DataFrame(cal))
    csv_save(dest/'TRAINING_HOLDING_EXCESS_RETURNS.csv',pd.DataFrame(Y,columns=u.columns).assign(signal=calendar.signal.to_numpy()))
    for name,arr in [('state_means',means),('state_covariance_low',covs[0]),('state_covariance_high',covs[1]),('pooled_covariance',pooled)]:
        csv_save(dest/(name+'.csv'),pd.DataFrame(arr))
    # Event labels use complete calendar ISO weeks; not the prospective GMV intervals.
    from experiments.final_methodology_run.data_stage1 import weekly_sum
    rv=weekly_sum(f.market_excess_return.pow(2)).reindex(dates).to_numpy()[1:]
    event=read(fit/'EVENT_MAP.json');threshold=float(np.quantile(rv,.8));labels=rv>threshold
    pp=path[['p_low','p_high']].to_numpy()[:-1];q=(pp*labels[:,None]).sum(0)/pp.sum(0)
    np.testing.assert_allclose([threshold,labels.mean()], [event['threshold'],event['event_rate']],atol=1e-12,rtol=0)
    np.testing.assert_allclose(q,event['q'],atol=1e-12,rtol=0);assert len(labels)==807
    csv_save(dest/'TRAINING_EVENT_LABELS.csv',pd.DataFrame(dict(signal=dates[:-1],target_end=dates[1:],next_rv=rv,event=labels,p_low=pp[:,0],p_high=pp[:,1])))
    fitted=dict(model={k:v for k,v in np.load(fit/'model.npz').items()},transforms={name:{k:v for k,v in np.load(fit/(name+'_transform.npz')).items()} for name in ('B','X')},
        restart=restart,event_map=event,support=read(fit/'RESULT.json'),grouping=group,
        ordering='low/high training risk; fixed final model reused without refit',fit_start=str(dates[0].date()),fit_end=str(dates[-1].date()))
    immutable_json(dest/'FITTED_PARAMETERS.json',fitted)
    immutable_json(dest/'TRAINING_REPRODUCTION.json',dict(passed=True,absolute_differences=diff,training_only=True,future_panel_constructed=False,
        target_atol=1e-10,probability_atol=1e-12,matrix_atol=1e-12,matrix_rtol=1e-8,event_label_count=807))
    return clean(obj),clean(group)
