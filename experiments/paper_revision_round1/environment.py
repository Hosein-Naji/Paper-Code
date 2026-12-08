from __future__ import annotations
import numpy as np
import pandas as pd
from experiments.final_methodology_run.panel_env import PortfolioEnv, action_to_effective, effective_to_action, reward_components
from experiments.final_methodology_run.common import SLEEVES

class RevisionEnv(PortfolioEnv):
    """Original T0 contract plus explicit X channels and frozen-policy T1 proxy."""
    def __init__(self, panel, cell, seed, partition='training', episode_weeks=52, cost_bp=10, clock='T0'):
        if cell not in ('R0','R1','RX0','RX1'): raise ValueError(cell)
        if clock not in ('T0','T1'): raise ValueError(clock)
        self.cell, self.cost_rate, self.clock = cell, cost_bp / 10000., clock
        super().__init__(panel, 'R0', seed, partition, episode_weeks)

    def _obs(self, row):
        extra = np.zeros(28, np.float32)
        if self.cell in ('RX0','RX1'): extra[:17] = self.panel['X'][row]
        score = self.panel['z'][row] if self.cell in ('R1','RX1') else np.zeros(1, np.float32)
        obs = np.r_[self.panel['B'][row], extra, score, self.previous_action].astype(np.float32)
        if obs.shape != (60,) or not np.isfinite(obs).all(): raise RuntimeError('observation contract')
        return obs

    def step(self, action):
        action = effective_to_action(action_to_effective(action)); target = action_to_effective(action)
        row = int(self.ids[self.offset + self.ptr]); start, end = int(self.panel['starts'][row]), int(self.panel['ends'][row])
        if end <= start: raise RuntimeError('empty interval')
        pretrade = self.holdings.copy()
        current = target.copy() if self.clock == 'T0' else pretrade.copy()
        turnover = float(np.abs(target[:13]-pretrade[:13]).sum()) if self.clock == 'T0' else None
        cost = self.cost_rate * turnover if self.clock == 'T0' else None
        # Preserve the historical arithmetic path exactly for T0 at 10 bp.
        wealth = 1-cost if self.clock == 'T0' else 1.
        gross=[]; net=[]; daily_weights=[]
        for i in range(start,end):
            daily_weights.append(current.copy())
            g=float(current[:13] @ self.panel['returns'][i] + current[-1]*self.panel['rf'][i]); gross.append(g)
            before=wealth; wealth*=1+g
            if 1+g <= 0: raise RuntimeError('insolvent gross portfolio')
            current=np.r_[current[:13]*(1+self.panel['returns'][i])/(1+g), current[-1]*(1+self.panel['rf'][i])/(1+g)]
            if i==start and self.clock=='T1':
                pretrade=current.copy(); turnover=float(np.abs(target[:13]-pretrade[:13]).sum()); cost=self.cost_rate*turnover
                wealth*=1-cost; current=target.copy()
            net.append(wealth-1 if i==start else wealth/before-1)
        gross=np.asarray(gross); net=np.asarray(net)
        terminated=bool(np.any(1+net<=0)); components=None if terminated else reward_components(net,gross,cost)
        self.holdings=current; self.previous_action=action; self.ptr+=1; self.steps+=1
        has_next=self.offset+self.ptr<len(self.ids)
        if not has_next: terminated=True
        truncated=bool(not terminated and self.partition=='training' and self.steps>=self.episode_weeks)
        nxt=self._obs(int(self.ids[self.offset+self.ptr])) if has_next and not terminated else np.zeros(60,np.float32)
        return nxt, components['reward'] if components else -1e6, terminated, truncated, dict(row=row,start=start,end=end,turnover=turnover,cost=cost,gross=gross,net=net,daily_weights=np.asarray(daily_weights),target=target,pretrade=pretrade,components=components,clock=self.clock,cost_date=self.panel['dates'][start])

def evaluate_policy(panel, partition, cell, name, action_fn, cost_bp=10, clock='T0'):
    env=RevisionEnv(panel,cell,0,partition,cost_bp=cost_bp,clock=clock); obs=env.reset(start=0); daily=[]; weekly=[]; targets=[]; wealth=1.; decision=0
    while True:
        action=action_fn(obs,decision); nxt,_,terminated,_,info=env.step(action); row=info['row']; targets.append(effective_to_action(info['target']))
        for j,date in enumerate(panel['dates'][info['start']:info['end']]):
            wealth*=1+info['net'][j]; w=info['daily_weights'][j]; exposure=w[:13].sum()
            daily.append(dict(strategy=name,partition=partition,date=date,decision=decision,gross_return=info['gross'][j],net_return=info['net'][j],risk_free_return=panel['rf'][info['start']+j],transaction_cost=info['cost'] if j==0 else 0.,wealth=wealth,risky_exposure=exposure,cash_weight=w[-1],normalized_risky_hhi=float(np.square(w[:13]/exposure).sum()) if exposure>1e-12 else np.nan,effective_weight_hhi=float(np.square(w).sum()),**{f'weight_{s}':w[k] for k,s in enumerate(SLEEVES)}))
        weekly.append(dict(strategy=name,partition=partition,signal_date=panel['signals'][row],execution_date=panel['executions'][row],holding_end_date=panel['dates'][info['end']-1],gross_return=float(np.prod(1+info['gross'])-1),net_return=float(np.prod(1+info['net'])-1),risk_free_return=float(np.prod(1+panel['rf'][info['start']:info['end']])-1),ending_wealth=wealth,turnover=info['turnover'],cost_fraction=info['cost'],**{f'pretrade_{s}':info['pretrade'][k] for k,s in enumerate(SLEEVES)},pretrade_cash=info['pretrade'][-1],**{f'target_{s}':info['target'][k] for k,s in enumerate(SLEEVES)},target_cash=info['target'][-1],z_t=panel['z_raw'][row],clock=clock,cost_bp=cost_bp))
        decision+=1
        if terminated: break
        obs=nxt
    d,w=pd.DataFrame(daily),pd.DataFrame(weekly)
    if not np.isfinite(d.net_return).all() or abs(d.wealth.iloc[-1]-np.prod(1+d.net_return))>1e-10:raise RuntimeError('accounting inconsistency')
    return d,w,np.asarray(targets)
