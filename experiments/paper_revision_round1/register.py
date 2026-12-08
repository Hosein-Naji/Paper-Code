from __future__ import annotations
from datetime import datetime, timezone
from .core import *

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / 'candidate_registry.json'
    if destination.exists():
        existing = json.loads(destination.read_text(encoding='utf-8'))
        if existing.get('identity') != 'paper_revision_round1_20261002_v1': raise RuntimeError('foreign candidate registry')
        print('Existing prospective registry retained'); return
    rows=[]
    for cell in CELLS:
        rows.append(dict(id=cell, family='SAC_T0', score=cell in ('R1','RX1'), full_X=cell in ('RX0','RX1'), seeds=list(SEEDS), updates_per_job=100000, status='equivalence_pending' if cell=='R0' else 'registered_pending', comparison={'R0':'baseline','R1':'R0','RX0':'R0','RX1':'RX0'}[cell]))
    configs=[('C0',0,'none'),('C1-z',.25,'S1'),('Cmean-z',.25,'training_mean_S1'),('C1-prob',.25,'S4'),('Cmean-prob',.25,'training_mean_S4'),('C1-z-lambda0.10',.10,'S1'),('Cmean-z-lambda0.10',.10,'training_mean_S1'),('C1-z-lambda0.50',.50,'S1'),('Cmean-z-lambda0.50',.50,'training_mean_S1')]
    for name,lam,score in configs: rows.append(dict(id=name,family='conventional_T0',outer_weight=lam,inner_shrinkage=.25,score=score,status='registered_pending'))
    protocol=dict(identity='paper_revision_round1_20261002_v1',created_utc=datetime.now(timezone.utc).isoformat(),authorization='user execution of CODEX_PAPER_REVISION_ROUND_1_PROMPT.md',prompt_sha256=digest(Path('C:/Users/User/Downloads/CODEX_PAPER_REVISION_ROUND_1_PROMPT.md')),prospective_for_new_candidates=True,historical_evaluation_previously_inspected=True,
        samples=dict(training=['1991-01-01','2013-12-31'],validation=['2014-01-01','2018-12-31'],evaluation=['2019-01-01','2025-12-31']),
        candidates=rows,observation=dict(total=60,B=list(range(17)),X=list(range(17,34)),reserved_zeros=list(range(34,45)),score=45,previous_action=list(range(46,60)),B_order='retain historical numerical alphabetic loaded order; relabel',X_order='declared FEATURES; explicit column selection after labeled transforms'),
        fit_rule='training only, retained numerical HMM parameters and teacher; reconcile weighted q and training moments',training=dict(max_new_jobs=20,intended_new_jobs=15,R0_reuse_requires_effective_equivalence=True,teacher='historical common_training_teacher.pt; zero weights 17:46',updates=100000,episodes=52,learning_starts=5000,replay=105000,batch=256,gamma=1,hidden=[128,128],checkpoint_rule=list(ENSEMBLE),checkpoint_aggregation='equal effective-weight averaging on each ensemble own executed path',named_rng_streams='historical stream_seeds: model/exploration/replay/episode_dates/starting_holdings'),
        constraints=dict(RL='long only unlevered 13 risky simplex composition times [0,1] exposure; no industry cap',conventional='fully invested risky, industry cap .20, VUSTX cap 1',rolling_weeks=52,target_update_band='strict distance < .02 from previous target retains target then rebalances',no_trade='only C0,C1-z,Cmean-z; distance from current drifted holdings < .02 skips rebalance and cost'),
        clocks=dict(T0='idealized new target before next market date full daily return',T1='old holdings earn next market date full return; drift; rebalance and cost at close; new target earns following date'),
        sensitivities=dict(cost_bp=[0,5,10,25,50],cost_cells=['R0','R1','RX0','RX1','C0','C1-z','Cmean-z'],clock_T1_cells=['R0','R1','C0','C1-z','Cmean-z'],early_historical_T1=['historical R0','historical R1'],no_trade_cells=['C0','C1-z','Cmean-z'],score_candidates=['S1','S2','S3','S4'],redundancy='full standardized array equivalence before additional training; only S1 training authorized'),
        inference=dict(primary='paired mean seed annualized weekly excess Sharpe R1-R0',secondary_RL=['RX1-RX0','RX0-R0','R1-RX0','RX1-R1'],secondary_conventional=['C1-z-C0','C1-z-Cmean-z','C1-prob-Cmean-prob','C1-z-lambda0.10-Cmean-z-lambda0.10','C1-z-lambda0.50-Cmean-z-lambda0.50'],weekly='ISO weeks incl partial; compound net and RF separately; subtract gross factors; sample SD annualize sqrt52',bootstrap='synchronized stationary',draws=10000,blocks=[2,4,8,13],main_block=4,seed=20261002,seed_time='resample whole paired seeds plus synchronized time blocks; five empirical pairs',multiplicity='nominal only; no Holm family added',annual_years=list(range(2019,2026)),leave_one_year_out=True),
        mechanism=dict(combinations=['R0comp_R0exp','R0comp_R1exp','R1comp_R0exp','R1comp_R1exp'],constant_exposure='mean training policy target exposure per cell and seed, fixed composition source path; recompute drift and costs',zero_exposure_concentration='normalized risky HHI missing when exposure zero',interpretation='retrospective constructed portfolios, not causal decomposition'),
        future_only=['macro-only SAC','PPO matched pair','TD3 matched pair','persistence-aware placebo training','matched feasible action pairs','additional seeds','drifted holdings and memory control'],selection='all registered variants reported; no evaluation-based feature/seed/timing/checkpoint/candidate selection; smoke for technical validity only')
    write_json(destination,protocol)
    (OUT/'ROUND_1_PROTOCOL.md').write_text('# Prospective round-one protocol\n\nCreated before new candidate portfolio evaluation. Historical 2019–2025 results have already been inspected; this is not a pristine holdout or retrospective preregistration.\n\n```json\n'+json.dumps(protocol,indent=2,ensure_ascii=False)+'\n```\n',encoding='utf-8')
    write_json(OUT/'run_registry.json',dict(identity=protocol['identity'],jobs=[dict(id=f'{cell}__seed{seed}',cell=cell,seed=seed,status='equivalence_pending' if cell=='R0' else 'pending',updates=100000) for seed in SEEDS for cell in CELLS]))
    print('Registered 4 SAC cells, 9 conventional candidates and bounded sensitivities before evaluation.')

if __name__=='__main__':main()
