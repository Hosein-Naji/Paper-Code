import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, Holiday, nearest_workday,
    USMartinLutherKingJr,USPresidentsDay,GoodFriday,USMemorialDay,USLaborDay,USThanksgivingDay)
from pandas.tseries.offsets import CustomBusinessDay
from .common import OUT,save

class NYSEHolidays(AbstractHolidayCalendar):
    # New Year's Saturday does not close preceding Friday on NYSE.
    rules=[Holiday('NewYear',month=1,day=1,observance=lambda d:d+pd.Timedelta(days=1) if d.weekday()==6 else d),
        USMartinLutherKingJr,USPresidentsDay,GoodFriday,USMemorialDay,
        Holiday('Juneteenth',month=6,day=19,start_date='2022-01-01',observance=nearest_workday),
        Holiday('Independence',month=7,day=4,observance=nearest_workday),USLaborDay,USThanksgivingDay,
        Holiday('Christmas',month=12,day=25,observance=nearest_workday)]

def sessions(start='2004-01-01',end='2026-07-05'):
    ix=pd.date_range(start,end,freq=CustomBusinessDay(calendar=NYSEHolidays()))
    special=pd.to_datetime(['2004-06-11','2007-01-02','2012-10-29','2012-10-30','2018-12-05','2025-01-09'])
    return ix.difference(special)

def weekly(daily,calendar=None):
    dates=pd.DatetimeIndex(daily.date);calendar=sessions(str(dates.min().year-1)+'-12-20',str(dates.max().year+1)+'-01-07') if calendar is None else pd.DatetimeIndex(calendar)
    iso=dates.isocalendar();rows=[]
    for year,week in dict.fromkeys(zip(iso.year,iso.week)):
        mask=(iso.year.to_numpy()==year)&(iso.week.to_numpy()==week);d=dates[mask]
        ci=calendar.isocalendar();expected=calendar[(ci.year.to_numpy()==year)&(ci.week.to_numpy()==week)]
        block=daily.loc[mask];net=float(np.prod(1+block.net_return)-1);rf=float(np.prod(1+block.RF)-1)
        rows.append(dict(year=int(year),week=int(week),date=d[-1],start=d[0],days=len(d),expected_days=len(expected),
                         complete=d.equals(expected),net_return=net,RF=rf,excess_return=net-rf))
    return pd.DataFrame(rows)

def sharpe(x):
    x=np.asarray(x,float)
    return float(x.mean()/x.std(ddof=1)*np.sqrt(52)) if len(x)>1 and x.std(ddof=1)>1e-12 else None

def metrics(daily,w):
    q=w.loc[w.complete];x=q.excess_return.to_numpy();r=q.net_return.to_numpy()
    wealth=daily.wealth.to_numpy();draw=wealth/np.maximum.accumulate(np.r_[1.,wealth])[1:]-1
    years=((pd.Timestamp(daily.date.iloc[-1])-pd.Timestamp(daily.date.iloc[0])).days+1)/365.25
    cagr=float(wealth[-1]**(1/years)-1);mdd=float(draw.min());down=float(np.sqrt(np.mean(np.minimum(x,0)**2))) if len(x) else 0.
    var=float(-np.quantile(r,.05,method='linear')) if len(r) else None
    tail=r[r<=-var] if var is not None else np.array([])
    h=np.stack(daily.holdings);e=h[:,:13].sum(1);shape=np.divide(h[:,:13],e[:,None],out=np.zeros_like(h[:,:13]),where=e[:,None]>1e-12)
    return dict(weekly_excess_sharpe=sharpe(x),weekly_excess_vol=float(x.std(ddof=1)*np.sqrt(52)) if len(x)>1 else None,net_total_return=float(wealth[-1]-1),CAGR=cagr,max_daily_drawdown=mdd,
        weekly_excess_Sortino=float(np.sqrt(52)*x.mean()/down) if down>1e-12 else None,Calmar=cagr/abs(mdd) if mdd< -1e-12 else None,
        weekly_net_VaR05_loss=var,weekly_net_ES05_loss=float(-tail.mean()) if len(tail) else None,tail_count=len(tail),tail_convention='linear 5% quantile; all rows <= quantile including ties',
        complete_weeks=len(q),all_daily_rows=len(daily),excluded_partial_weeks=int((~w.complete).sum()),
        start=str(pd.Timestamp(daily.date.iloc[0]).date()),end=str(pd.Timestamp(daily.date.iloc[-1]).date()),
        mean_exposure=float(e.mean()),mean_cash=float(h[:,-1].mean()),mean_Treasury=float(h[:,12].mean()),
        risky_HHI=float((shape[e>1e-12]**2).sum(1).mean()) if (e>1e-12).any() else None,
        whole_HHI=float((h*h).sum(1).mean()),zero_exposure_rows=int((e<=1e-12).sum()),
        turnover=float(daily.turnover_weight_distance.sum()),fee_fractions=float(daily.fee_fraction_pretrade_wealth.sum()),fee_dollars=float(daily.fee_dollars.sum()))

def calendar_evidence():
    from .common import ROOT
    fac=pd.read_parquet(ROOT/'artifacts/four_cell_v2/data/factors_daily.parquet')
    expected=sessions('2004-01-02','2026-06-30');actual=pd.DatetimeIndex(fac.loc['2004-01-02':'2026-06-30'].index).normalize()
    missing=expected.difference(actual);unexpected=actual.difference(expected)
    save(OUT/'CALENDAR.json',dict(authority='https://www.nyse.com/markets/hours-calendars',
        rules='NYSE holiday rules plus known special closures; compared to French daily market sessions; early closes remain sessions',
        missing_expected=missing.astype(str).tolist(),unexpected=unexpected.astype(str).tolist(),passed=len(missing)==len(unexpected)==0,
        final_session='2026-06-30',first_session='2020-01-02',last_full_week_end='2026-06-26',
        final_partial_sessions=['2026-06-29','2026-06-30'],last_signal='2026-06-26',last_executable_order='2026-06-29',
        opening_signal='2020-01-03',first_order='2020-01-06',initial_account='cash at Jan 2 opening; no imported Dec 2019 target',
        expiry='any signal whose next exchange close > endpoint is recorded unexecuted and expires; no liquidation'))
    pd.DataFrame({'session':expected}).to_csv(OUT/'EXCHANGE_SESSIONS.csv',index=False)
