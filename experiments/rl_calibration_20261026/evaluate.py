"""Validation-only evaluator; preparation exercises synthetic panels only."""
import copy
import numpy as np
import pandas as pd
import torch
from .agent import Actor
from .common import check_stop, save
from experiments.rl_development_20261024.evaluate import weekly_frame, metrics
from experiments.foundation_revision_20261024.contracts import observation
from experiments.foundation_revision_20261024.accounting import daily_close, action_to_holdings

def evaluate(panel, actor_state, arm, *, dest=None, budget=None, purpose='user_calibration'):
    if purpose != 'user_calibration' and not getattr(panel, 'synthetic', False):
        raise ValueError('Engineering evaluator requires an explicit synthetic panel; no new real-data validation rollout')
    with torch.random.fork_rng(devices=[]):
        actor=Actor(60,13,(128,128))
    actor.load_state_dict(copy.deepcopy(actor_state));actor.eval()
    generator=torch.Generator().manual_seed(606606)
    signalmap={panel.dates[i]:i for i in np.flatnonzero(panel.valid)}
    dates=panel.u.loc['2014-01-01':'2018-12-31'].index
    if dates.empty or dates.max()>pd.Timestamp('2018-12-31'):
        raise ValueError('Invalid validation calendar')
    h=np.r_[np.zeros(13),1.];wealth=1.;pending=None;rows=[];decisions=[]
    for date in dates:
        check_stop()
        if budget:budget.wall()
        h,wealth,row=daily_close(h,wealth,panel.u.loc[date].to_numpy(),
                                 float(panel.f.loc[date,'risk_free_return']),target=pending)
        executed=pending is not None;pending=None
        rows.append({'date':date,'RF':float(panel.f.loc[date,'risk_free_return']),
                     'wealth':wealth,'risky_exposure':float(h[:13].sum()),'cash_weight':float(h[-1]),
                     'holdings':h.tolist(),'executed_order':executed,**row})
        if date in signalmap:
            i=signalmap[date];obs=observation(panel.B[i],panel.X[i],panel.z[i],h,arm)
            with torch.no_grad():action=actor.sample(torch.tensor(obs).unsqueeze(0),generator,True)[0][0].numpy()
            pending=action_to_holdings(action)
            position=panel.u.index.get_loc(date)+1
            decisions.append({'signal':date,'execution_close':panel.u.index[position] if position<len(panel.u) else None,
                              'current_holdings':h.tolist(),'composition_exposure_action':action.tolist(),
                              'target':pending.tolist(),
                              'target_L1_change':float(abs(pending-np.asarray(decisions[-1]['target'])).sum()) if decisions else None,
                              'target_retention_rule':False})
    daily=pd.DataFrame(rows);weekly=weekly_frame(daily,panel.u.index);result=metrics(daily,weekly)
    result.update(action_variation_mean_L1=float(np.mean([x['target_L1_change'] for x in decisions[1:]])) if len(decisions)>1 else None,
                  signals=len(decisions),evaluation_mode='full_validation' if purpose=='user_calibration' else 'synthetic_fixture',
                  continuous_own_holdings_no_annual_reset=True,purpose=purpose)
    if dest is not None:
        dest.mkdir(parents=True,exist_ok=True)
        daily.to_parquet(dest/'daily_path.parquet',index=False)
        pd.DataFrame(decisions).to_parquet(dest/'weekly_decisions.parquet',index=False)
        weekly.to_csv(dest/'weekly_performance.csv',index=False)
        save(dest/'METRICS.json',result)
        save(dest/'BOUNDARY_OWNERSHIP.json',{
            'opening':daily.head(8).date.astype(str).tolist(),'closing':daily.tail(8).date.astype(str).tolist(),
            'unexecuted_pending_order_at_end':pending is not None,'no_post2018_return':True})
    return daily,weekly,result
