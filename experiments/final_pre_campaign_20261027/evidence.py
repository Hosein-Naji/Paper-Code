"""Saved-path final table/figure generators; called only after frozen user run."""
import numpy as np
import pandas as pd
from .common import *
from .calendar_metrics import sharpe
from .inference import contrasts,PLACEBO_LENGTHS

def annual_daily(daily):
    rows=[];dates=pd.DatetimeIndex(daily.date);wealth=daily.wealth.to_numpy(float)
    for year in sorted(set(dates.year)):
        ids=np.flatnonzero(dates.year==year);q=daily.iloc[ids];prior=1. if ids[0]==0 else wealth[ids[0]-1]
        local=wealth[ids]/prior;dd=local/np.maximum.accumulate(np.r_[1.,local])[1:]-1
        rows.append(dict(year=int(year),label='half-year 2026' if year==2026 else 'calendar year',days=len(q),
            net_return=float(wealth[ids[-1]]/prior-1),within_year_drawdown=float(dd.min()),account_reset=False,
            turnover=float(q.turnover_weight_distance.sum()),fee_fractions=float(q.fee_fraction_pretrade_wealth.sum()),fee_dollars=float(q.fee_dollars.sum()),
            mean_exposure=float(np.stack(q.holdings)[:,:13].sum(1).mean())))
    return rows

def paired_stability(paths):
    seeds=list(paths);dates=pd.DatetimeIndex(paths[seeds[0]]['B'].date);years=dates.year;rows=[]
    for year in sorted(set(years)):
        for mode in ('annual','leave_one_year_out'):
            mask=years==year if mode=='annual' else years!=year;levels={a:[] for a in ARMS}
            for seed in seeds:
                for arm in ARMS:
                    p=paths[seed][arm]
                    if not pd.DatetimeIndex(p.date).equals(dates):raise ValueError('Stability path alignment differs')
                    levels[arm].append(sharpe(p.loc[mask,'excess_return']))
            valid=all(v is not None for seq in levels.values() for v in seq)
            rows.append(dict(year=int(year),mode=mode,n_weeks=int(mask.sum()),paired_seed_count=len(seeds),
                             **contrasts(levels)) if valid else dict(year=int(year),mode=mode,undefined=True))
    return rows

def generate(root):
    dest=root/'evidence';dest.mkdir(exist_ok=True)
    table1=[]
    for arm in ARMS+('Bp','BXp'):
        table1.append(dict(arm=arm,base=17,X=17 if 'X' in arm else 0,z='training-library surrogate' if arm.endswith('p') else 'genuine filtered p_high' if arm.endswith('z') else 'zero',
            holdings=14,stored_observation_slots=60,hidden='128/128',cash=True,risky_caps=1.,fee_bp=10))
    pd.DataFrame(table1).to_csv(dest/'TABLE_I_INFORMATION_AND_CONSTRAINTS.csv',index=False)
    metrics=pd.read_csv(root/'ALL_POLICY_METRICS.csv');metrics.to_csv(dest/'TABLE_IV_ALL_LEVELS_AND_BEHAVIOR.csv',index=False)
    summaries=[]
    numeric=metrics.select_dtypes(include='number').columns.difference(['seed'])
    for (algorithm,arm,evaluation),g in metrics.groupby(['algorithm','arm','evaluation']):
        for col in numeric:summaries.append(dict(algorithm=algorithm,arm=arm,evaluation=evaluation,metric=col,mean=g[col].mean(),SD=g[col].std(ddof=1),n=g[col].notna().sum()))
    pd.DataFrame(summaries).to_csv(dest/'ALL_METRIC_SEED_SUMMARIES.csv',index=False)
    seed_rows=[];annual=[];paths={};date=None;wealth=[]
    for algorithm in ('SAC','PPO','TD3'):
        seeds=(11,23,47,59,71,83,97,109,127,139) if algorithm=='SAC' else (11,23,47,59,71)
        for seed in seeds:
            arms=ARMS+('Bp','BXp') if algorithm=='SAC' else ARMS;levels={}
            for arm in arms:
                base=root/'jobs'/f'{algorithm}__s{seed}__{arm}'/'evaluation/fee0.001_bandNone'
                levels[arm]=read(base/'METRICS.json')['weekly_excess_sharpe']
                d=pd.read_parquet(base/'daily_path.parquet');annual += [dict(algorithm=algorithm,seed=seed,arm=arm,**r) for r in annual_daily(d)]
                if algorithm=='SAC' and arm in ARMS:
                    w=pd.read_csv(base/'weekly.csv',parse_dates=['date']);paths.setdefault(seed,{})[arm]=w.loc[w.complete].reset_index(drop=True)
                    wealth.append(dict(seed=seed,arm=arm,wealth=d.wealth.to_numpy(),date=pd.DatetimeIndex(d.date)))
            seed_rows.append(dict(algorithm=algorithm,seed=seed,**{f'Sharpe_{a}':v for a,v in levels.items()},
                **(contrasts(levels) if all(v is not None for v in levels.values()) else {})))
    pd.DataFrame(seed_rows).to_csv(dest/'TABLE_III_PAIRED_SEED_LEVELS_AND_EFFECTS.csv',index=False)
    pd.DataFrame(annual).to_csv(dest/'ANNUAL_DAILY_BEHAVIOR.csv',index=False)
    pd.DataFrame(paired_stability(paths)).to_csv(dest/'ANNUAL_AND_LOYO_PAIRED_CONTRASTS.csv',index=False)
    references=[]
    for file in (root/'benchmarks').glob('*/METRICS.json'):references.append(dict(reference=file.parent.name,**read(file)))
    for name in ('market','RF'):
        base=root/'published'/name;d=pd.read_parquet(base/'daily_path.parquet');w=pd.read_csv(base/'weekly.csv');q=w.loc[w.complete]
        wealth_=d.wealth.to_numpy();draw=wealth_/np.maximum.accumulate(np.r_[1.,wealth_])[1:]-1
        years=((pd.Timestamp(d.date.iloc[-1])-pd.Timestamp(d.date.iloc[0])).days+1)/365.25
        references.append(dict(reference=name,weekly_excess_sharpe=sharpe(q.excess_return),net_total_return=wealth_[-1]-1,CAGR=wealth_[-1]**(1/years)-1,
            max_daily_drawdown=float(draw.min()),weekly_excess_vol=float(q.excess_return.std(ddof=1)*np.sqrt(52)),definition='published series; no invented replication fees'))
    pd.DataFrame(references).to_csv(dest/'TABLE_V_BENCHMARK_LEVELS_AND_SENSITIVITIES.csv',index=False)
    event=pd.read_csv(root/'STAGE1_DATED_EVENTS.csv');save(dest/'TABLE_VI_FORECAST_METRICS.json',read(root/'STAGE1_DIAGNOSTICS.json'))
    groups=[]
    for high,g in event.groupby('high_state'):groups.append(dict(high_state=bool(high),n=len(g),events=int(g.event.sum()),event_rate=float(g.event.mean()),next_rv_mean=float(g.next_rv.mean())))
    pd.DataFrame(groups).to_csv(dest/'TABLE_VI_STATE_GROUPS.csv',index=False)
    # No attention, exposure-matched causal claim or untrained input replacement.
    associations=[]
    for seed in paths:
        for arm in ARMS:
            dec=pd.read_parquet(root/'jobs'/f'SAC__s{seed}__{arm}'/'evaluation/fee0.001_bandNone/decisions.parquet')
            target=np.stack(dec.proposed_effective_target);exposure=target[:,:13].sum(1)
            associations.append(dict(seed=seed,arm=arm,target_exposure_mean=float(exposure.mean()),
                target_exposure_SD=float(exposure.std()),signal_exposure_correlation=float(np.corrcoef(dec.z,exposure)[0,1]) if dec.z.std()>1e-12 and exposure.std()>1e-12 else None,
                interpretation='descriptive own-account decisions; no causal mechanism attribution'))
    pd.DataFrame(associations).to_csv(dest/'POLICY_DECISION_DESCRIPTIONS.csv',index=False)
    intervals=[]
    for file in (root/'inference').rglob('BOOTSTRAP_L*.json'):
        result=read(file)
        for mode,items in result['intervals'].items():
            for contrast,values in items.items():intervals.append(dict(family=file.parent.name,length=result['length'],mode=mode,contrast=contrast,point=result['point'][contrast],**values))
    pd.DataFrame(intervals).to_csv(dest/'TABLE_II_CONTRASTS_AND_APPROXIMATE_INTERVALS.csv',index=False)
    cost=[]
    for (algorithm,evaluation,seed),g in metrics.groupby(['algorithm','evaluation','seed']):
        levels={r['arm']:r['weekly_excess_sharpe'] for _,r in g.iterrows()}
        if all(a in levels and pd.notna(levels[a]) for a in ARMS):cost.append(dict(algorithm=algorithm,evaluation=evaluation,seed=int(seed),**contrasts(levels)))
    pd.DataFrame(cost).to_csv(dest/'COST_AND_NO_ORDER_PAIRED_EFFECTS.csv',index=False)
    # Figures distinguish seed quantile bands from confidence intervals.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for drawdown in (False,True):
        fig,ax=plt.subplots(figsize=(8,4))
        for arm in ARMS:
            group=[r for r in wealth if r['arm']==arm];v=np.stack([r['wealth'] for r in group])
            if drawdown:v=v/np.maximum.accumulate(np.c_[np.ones(len(v)),v],axis=1)[:,1:]-1
            ax.plot(group[0]['date'],v.mean(0),label=arm)
            lo,hi=np.quantile(v,[.1,.9],axis=0);ax.fill_between(group[0]['date'],lo,hi,alpha=.12)
        ax.set_ylabel('Mean seed drawdown' if drawdown else 'Mean seed wealth');ax.legend(loc='upper left');ax.set_title('10 seed policies; shaded 10–90% seed range, not a confidence interval')
        fig.tight_layout();stem='FIGURE_DRAWDOWN' if drawdown else 'FIGURE_WEALTH';fig.savefig(dest/(stem+'.pdf'));fig.savefig(dest/(stem+'.png'),dpi=180);plt.close(fig)
    save(dest/'GENERATOR_RECORD.json',dict(utc=utc(),main_status='all required frozen paths verified',
        inference_tables='main/inference/BOOTSTRAP_L*.json; main/inference/placebo_L13,L26/',
        limitations='descriptive seed/behavior and approximate conditional uncertainty; no causal decomposition, selection or HMM uncertainty correction'))
