"""Descriptive feature sensitivity, source-claim checks and static figures."""
import torch
import numpy as np
import pandas as pd
from .common import *
from experiments.foundation_revision_20261024.contracts import FEATURES,B_NAMES

def finish():
    jac=pd.read_csv(OUT/'STAGE1C_JACOBIAN_ALL.csv')
    ranking=jac.groupby(['coordinate','feature'],as_index=False).agg(mean_absolute_effective_weight_Jacobian_L1=('mean_absolute_effective_weight_Jacobian_L1','mean'),
        evaluated_ensembles=('arm','size'),signals_per_ensemble=('signals','min')).sort_values('mean_absolute_effective_weight_Jacobian_L1',ascending=False)
    csv(OUT/'STAGE1C_FEATURE_RANKING.csv',ranking.loc[ranking.coordinate.between(17,33)])
    f=pd.read_csv(OUT/'STAGE1C_INTERVENTION_EFFECTS.csv');summary=[]
    for variant,g in f.groupby('variant'):
        pivot=g.pivot(index='seed',columns='arm',values='Sharpe_change')
        row=dict(variant=variant,paired_seeds=len(pivot),BX_Sharpe_change=pivot.BX.mean(),BXz_Sharpe_change=pivot.BXz.mean(),
            change_in_BXz_minus_BX=(pivot.BXz-pivot.BX).mean(),BX_improved=int((pivot.BX>0).sum()),BXz_improved=int((pivot.BXz>0).sum()))
        summary.append(row)
    frame=pd.DataFrame(summary).sort_values('BX_Sharpe_change');csv(OUT/'STAGE1C_QUANTIFIED_SENSITIVITY_SUMMARY.csv',frame)
    year=[]
    for marker in (OUT/'stage1c').glob('*/*/COMPLETE.json'):
        meta=read(marker)['identity'];d=pd.read_parquet(marker.parent/'daily_path.parquet')
        g=d.loc[pd.DatetimeIndex(d.date).year==2022];h=np.stack(g.holdings)
        year.append(dict(seed=meta['seed'],arm=meta['arm'],variant=meta['variant'],year2022_net_return=float(np.prod(1+g.net_return)-1),year2022_mean_exposure=float(h[:,:13].sum(1).mean())))
    yy=pd.DataFrame(year);csv(OUT/'STAGE1C_2022_ALL_INTERVENTIONS.csv',yy)
    base=yy.loc[yy.variant=='factual__none'].set_index(['seed','arm']);yr=[]
    for r in yy.itertuples():
        b=base.loc[(r.seed,r.arm)];yr.append(dict(seed=r.seed,arm=r.arm,variant=r.variant,return_change=r.year2022_net_return-b.year2022_net_return,exposure_change=r.year2022_mean_exposure-b.year2022_mean_exposure))
    yr=pd.DataFrame(yr).groupby(['variant','arm'],as_index=False).agg(mean_2022_return_change=('return_change','mean'),mean_2022_exposure_change=('exposure_change','mean'),paired_seeds=('seed','size'))
    csv(OUT/'STAGE1C_2022_INTERVENTION_SUMMARY.csv',yr)
    bz=np.mean([read(OLD/'phase1/jobs'/f'SAC__s{s}__Bz'/'evaluation/fee0.001_bandNone/METRICS.json')['weekly_excess_sharpe'] for s in (11,23,47)])
    save(OUT/'STAGE1_PROMOTION_COVERAGE.json',dict(archive_horizon_candidates='all 11 complete four-arm panels are eligible for ranking on 11/23/47',
        historical_window_candidates='WO008 has47/59/71 and WO007 has11/23; no single source recipe/backend has requested11/23/47 panel. No heterogeneous pooling or missing-seed training is used to force promotion.',
        feature_interventions='Only BX/BXz are intervened, B/Bz remain the original deployed policies. Every such candidate fails the Bz>.55 requirement because its unchanged Bz mean is below it.',
        unchanged_Bz_initial_three_seed_mean=float(bz),all_feature_interventions_fail_Bz_absolute_gate=bool(bz<=.55)))
    # Verify advertised exact redundancies at the transformed policy input.
    a=np.load(OUT/'cache/arrays.npz');checks=[]
    for xn,bn in [('avg_corr63','avg_corr_63'),('pc1_share63','pc1_share_63')]:
        x=a['X'][:,FEATURES.index(xn)];b=a['B'][:,B_NAMES.index(bn)]
        checks.append(dict(X_feature=xn,B_feature=bn,maximum_absolute_transformed_difference=float(abs(x-b).max()),exactly_identical=np.array_equal(x,b)))
    save(OUT/'FEATURE_PREMISE_CHECKS.json',dict(exact_duplicate_checks=checks,B_has_market_drawdown='market_drawdown' in B_NAMES,
        directional_interpretation='Drawdown supplies path/direction information even though explicit momentum/bond features are absent.',
        log_vol_claim='Realized square-return measures and sample standard-deviation features may be related but exact redundancy is not assumed; their formulas/transform differ.',
        causal_core_identified=False,shared_five_features_fixed_from_work_order=[FEATURES[i] for i in SHARED],
        strongest_sensitivity_does_not_define_best_retrained_subset=True))
    zeros=frame.loc[frame.variant.str.endswith('__zero')].copy()
    core=ranking.loc[ranking.coordinate.between(17,33)].head(8).feature.tolist()
    noisy=zeros.loc[(zeros.BXz_Sharpe_change>0)&(zeros.change_in_BXz_minus_BX>0)]
    text=['# Feature diagnostics — measured sensitivity and limits','',
        'All interventions use frozen actors, their own evolving account, and the original ledger. Deletion means standardized input0 (training-center value); keep-only deletes other X inputs while preserving B/z/holdings. Permutations are fixed-seed offline rearrangements of test inputs and are explicitly noncausal diagnostics. Local Jacobians hold factual current holdings fixed; they differentiate the effective ensemble target with respect to standardized input, sum absolute sensitivities over14holdings, then average339signals. They do not include the derivative of future portfolio feedback.','',
        'The eight largest mean local X sensitivities are: '+', '.join(core)+'. Ranking by this derivative is not an identified optimal eight-feature input set. Correlated inputs, scale, nonlinear interactions and support shifts affect deletion/permutation results.','',
        '## Zero interventions that improve both BXz level and its BXz−BX increment','',noisy.to_markdown(index=False,floatfmt='.6f') if len(noisy) else 'None.','',
        'These are descriptive noise candidates for this frozen system; removal from a retrained system is not proven to improve performance. The full table includes every favorable and unfavorable intervention.','',
        '## All block interventions','',frame.loc[frame.variant.str.startswith('X_')].to_markdown(index=False,floatfmt='.6f'),'',
        '## 2022 block sensitivity','',yr.loc[yr.variant.str.startswith('X_')].to_markdown(index=False,floatfmt='.6f'),'',
        '## Premise verification','',json.dumps(read(OUT/'FEATURE_PREMISE_CHECKS.json'),indent=2),'']
    atomic(OUT/'FEATURE_DIAGNOSTIC_INTERPRETATION.md',markdown_prose('\n'.join(text)).encode('utf8'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'savefig.dpi':200})
    fig,ax=plt.subplots(figsize=(9,5));g=ranking.loc[ranking.coordinate.between(17,33)].sort_values('mean_absolute_effective_weight_Jacobian_L1')
    ax.barh(g.feature,g.mean_absolute_effective_weight_Jacobian_L1);ax.set_xlabel('Mean effective-weight Jacobian L1 per standardized input unit');ax.set_title('Frozen BX/BXz local sensitivity: 20 ensembles × 339 signals')
    fig.tight_layout();fig.savefig(OUT/'STAGE1_FEATURE_SENSITIVITY.png');fig.savefig(OUT/'STAGE1_FEATURE_SENSITIVITY.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));x=pd.read_csv(OUT/'STAGE1A_CONTRASTS.csv')
    single=x.loc[(x.policy.str.contains('_')==False)&x.contrast.isin(['Bz-B','BXz-BX'])]
    for contrast,g in single.groupby('contrast'):
        g=g.assign(point=g.policy.astype(int)).sort_values('point');ax.plot(g.point,g['mean'],marker='o',label=contrast)
    ax.axhline(0,color='black',linewidth=.8);ax.set_xlabel('Archived SAC learning cycles');ax.set_ylabel('Mean paired weekly excess Sharpe difference');ax.set_title('Exploratory archived horizon sweep; all 10 paired seeds');ax.legend();fig.tight_layout()
    fig.savefig(OUT/'STAGE1_HORIZON_EFFECTS.png');fig.savefig(OUT/'STAGE1_HORIZON_EFFECTS.pdf');plt.close(fig)
    from .stage1 import report
    report('COMPLETE')

if __name__=='__main__':finish()
