"""Independent saved daily/weekly arithmetic. No actor, environment or fitting."""
import numpy as np
import pandas as pd
from .common import *

def reproduce(dest):
    d=pd.read_parquet(dest/'daily_path.parquet');w=pd.read_csv(dest/'weekly.csv',parse_dates=['date']);stored=read(dest/'METRICS.json')
    dates=pd.DatetimeIndex(d.date);iso=dates.isocalendar();observed=[]
    for (year,week),g in d.assign(y=iso.year.to_numpy(),wk=iso.week.to_numpy()).groupby(['y','wk'],sort=False):
        observed.append((year,week,len(g),pd.Timestamp(g.date.iloc[-1]),float((1+g.net_return).prod()-1),float((1+g.RF).prod()-1)))
    assert len(observed)==len(w)
    for item,(_,row) in zip(observed,w.iterrows()):
        assert item[:3]==(row.year,row.week,row.days) and item[3]==row.date
        np.testing.assert_allclose(item[4:],[row.net_return,row.RF],rtol=0,atol=1e-12)
    np.testing.assert_allclose(w.excess_return,w.net_return-w.RF,rtol=0,atol=1e-12)
    net=d.net_return.to_numpy(float);wealth=np.cumprod(1+net);np.testing.assert_allclose(wealth,d.wealth,rtol=1e-12,atol=1e-12)
    q=w.loc[w.complete];x=q.excess_return.to_numpy();r=q.net_return.to_numpy();h=np.stack(d.holdings);e=h[:,:13].sum(1)
    sd=x.std(ddof=1) if len(x)>1 else np.nan;down=np.sqrt(np.mean(np.minimum(x,0)**2)) if len(x) else 0
    cagr=wealth[-1]**(365.25/((dates[-1]-dates[0]).days+1))-1
    dd=float(np.min(wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1));quant=np.quantile(r,.05) if len(r) else np.nan;tail=r[r<=quant]
    shape=h[e>1e-12,:13]/e[e>1e-12,None]
    result=dict(weekly_excess_sharpe=float(np.sqrt(52)*x.mean()/sd) if sd>1e-12 else None,
        weekly_excess_vol=float(np.sqrt(52)*sd) if len(x)>1 else None,net_total_return=float(wealth[-1]-1),CAGR=float(cagr),max_daily_drawdown=dd,
        weekly_excess_Sortino=float(np.sqrt(52)*x.mean()/down) if down>1e-12 else None,Calmar=float(cagr/abs(dd)) if dd< -1e-12 else None,
        weekly_net_VaR05_loss=float(-quant) if len(r) else None,weekly_net_ES05_loss=float(-tail.mean()) if len(tail) else None,
        mean_exposure=float(e.mean()),mean_cash=float(h[:,-1].mean()),mean_Treasury=float(h[:,12].mean()),risky_HHI=float(np.mean(np.sum(shape**2,1))) if len(shape) else None,
        whole_HHI=float(np.mean(np.sum(h*h,1))),turnover=float(d.turnover_weight_distance.sum()),fee_fractions=float(d.fee_fraction_pretrade_wealth.sum()),fee_dollars=float(d.fee_dollars.sum()))
    errors={}
    for key,value in result.items():
        assert (value is None)==(stored[key] is None),(str(dest),key,value,stored[key])
        if value is not None:
            errors[key]=abs(value-stored[key]);np.testing.assert_allclose(value,stored[key],atol=1e-10,rtol=1e-10)
    assert stored['complete_weeks']==len(q) and stored['all_daily_rows']==len(d)
    return dict(passed=True,rows=len(d),complete_weeks=len(q),max_absolute_error=max(errors.values(),default=0),errors=errors)
