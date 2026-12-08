"""Isolated final-fit panel. Deployment construction is release-gated by campaign."""
import numpy as np
import pandas as pd
from .common import *
from .calendar_metrics import sessions
from .inference import surrogate,PLACEBO_LENGTHS,sequence_description
from experiments.rl_calibration_20261026.environment import SignalEnvironment
from experiments.foundation_revision_20261024.contracts import LearningConfig,FEATURES,B_NAMES,SLEEVES

class FinalPanel:
    def __init__(self,deploy=False):
        dest=OUT/'final_hmm';r=read(dest/'RESULT.json')
        if not r['passed']:raise RuntimeError('Final HMM support gate failed')
        for name,digest in r['files'].items():
            if sha(dest/name)!=digest:raise ValueError('Final fit artifact changed: '+name)
        path=pd.read_parquet(dest/'training_signals.parquet');inp=np.load(dest/'inputs.npz')
        self.dates=pd.DatetimeIndex(path.signal_date);self.B=inp['B'];self.X=inp['X'];self.z=inp['z']
        self.train=np.ones(len(self.dates),bool);self.valid=~self.train
        self.u=pd.read_parquet(dest/'daily_risky_training.parquet');self.f=pd.read_parquet(dest/'daily_factors_training.parquet')
        self.config=LearningConfig();self.signature=object_hash(r['files']);self.deploy=deploy
        self.surrogates={}
        for seed in PLACEBO_LENGTHS:
            p=OUT/'placebos'/f'seed{seed}.npz'
            if p.exists():self.surrogates[seed]=np.load(p)['z']
        if deploy:self._deployment()
    def environment(self,arm,seed,chunk=52):
        tr=self.train;u=self.u.loc[:'2019-12-31'];f=self.f.loc[u.index]
        z=self.surrogates[seed][:tr.sum()] if arm in ('Bp','BXp') else self.z[tr]
        return SignalEnvironment(u.index,u.to_numpy(),f.risk_free_return.to_numpy(),self.dates[tr],self.B[tr],self.X[tr],z,
            cutoff='2019-12-31',arm={'Bp':'Bz','BXp':'BXz'}.get(arm,arm),seed=seed,chunk=chunk,training=True,config=self.config)
    def for_arm(self,arm,seed):
        import copy
        result=copy.copy(self)
        if arm in ('Bp','BXp'):result.z=self.surrogates[seed][:len(self.dates)].copy()
        return result
    def _deployment(self):
        from .sources import yahoo,fred
        from experiments.final_methodology_run.data_stage1 import raw_features,weekly_last
        from experiments.foundation_completion_20261024.hmm import emissions
        from scipy.special import logsumexp
        if not read(OUT/'sources/RECONCILIATION.json')['ready']:raise RuntimeError('Source coverage blocker')
        dest=OUT/'final_hmm';u_old=self.u.copy();train_dates=self.dates.copy()
        industries=pd.read_parquet(ROOT/'artifacts/four_cell_v2/data/industry_vw_simple_returns.parquet').loc['2004-01-02':'2026-06-30',list(SLEEVES[:-1])]
        f=pd.read_parquet(ROOT/'artifacts/four_cell_v2/data/factors_daily.parquet').loc[industries.index]
        historical,_=yahoo(ROOT/'outputs/final_paper_evaluation/raw/VUSTX_yahoo_chart.json');tail,_=yahoo(OUT/'sources/VUSTX.json')
        bond=pd.concat([u_old.VUSTX,historical.adjusted_close.pct_change(fill_method=None).loc['2020-01-01':'2025-12-31'],tail.adjusted_close.pct_change(fill_method=None).loc['2026-01-01':'2026-06-30']])
        u=industries.join(bond.rename('VUSTX'))
        if u.isna().any().any() or f[['risk_free_return','market_total_return','market_excess_return']].isna().any().any():raise ValueError('Missing required final returns; never fill')
        if not u.index.equals(sessions('2004-01-02','2026-06-30')):raise ValueError('Final return/calendar disagreement')
        np.testing.assert_array_equal(u.loc[u_old.index].to_numpy(),u_old.to_numpy())
        macro=pd.DataFrame(index=u.index)
        for sid in ('VIXCLS','BAA10Y','T10Y2Y'):
            old=fred(ROOT/f'outputs/final_paper_evaluation/raw/{sid}_FRED.csv',sid).loc['2004-01-02':'2025-12-31']
            new=fred(OUT/f'sources/{sid}.csv',sid).loc['2026-01-01':'2026-06-30']
            macro[sid]=pd.concat([old,new]).reindex(u.index).ffill().shift(1)
        x,b,_=raw_features(dict(u1=u,factors=f,macro=macro));x=weekly_last(x).loc[:,list(FEATURES)].iloc[1:]
        x=x.loc[:'2026-06-26'];b=weekly_last(b).reindex(x.index).loc[:,list(B_NAMES)]
        oldx=pd.read_parquet(dest/'raw_weekly_X.parquet');oldb=pd.read_parquet(dest/'raw_weekly_B.parquet')
        np.testing.assert_array_equal(x.loc[train_dates].to_numpy(),oldx.to_numpy());np.testing.assert_array_equal(b.loc[train_dates].to_numpy(),oldb.to_numpy())
        def apply(frame,label):
            t=np.load(dest/(label+'_transform.npz'));return (np.clip(frame.to_numpy(),t['lower'],t['upper'])-t['mean'])/t['scale']
        X=apply(x,'X');B=apply(b,'B');model=dict(np.load(dest/'model.npz'));restart=read(dest/'FORWARD_RESTART.json')
        train=np.asarray(x.index<='2019-12-31');future=np.flatnonzero(~train);p=np.zeros((len(x),2));p[train]=pd.read_parquet(dest/'training_signals.parquet')[['p_low','p_high']].to_numpy()
        logp=np.array(restart['terminal_log_filtered'])
        for i in future:
            row=logsumexp(logp[:,None]+model['log_A'],axis=0)+emissions(X[i:i+1],model['mu'],model['var'],model['nu'])[0][0]
            logp=row-logsumexp(row);p[i]=np.exp(logp)
        self.u=u;self.f=f;self.B=B;self.X=X;self.z=(p[:,1]-restart['z_mean'])/restart['z_scale'];self.p_high=p[:,1]
        self.dates=x.index;self.train=train;self.valid=~train
        self.signature=object_hash(dict(fit=self.signature,source=read(OUT/'sources/RECONCILIATION.json'),deployment_end='2026-06-30'))
        self.raw_x=x

def prepare_placebos():
    dest=OUT/'placebos';dest.mkdir(exist_ok=True)
    inp=np.load(OUT/'final_hmm/inputs.npz');library=inp['z'];cal=sessions('2020-01-01','2026-07-05')
    iso=cal.isocalendar();ends=pd.Series(cal,index=cal).groupby([iso.year.to_numpy(),iso.week.to_numpy()]).last()
    test=ends[(ends>='2020-01-01')&(ends<='2026-06-30')]
    size=len(library)+len(test);records=[]
    for seed,L in PLACEBO_LENGTHS.items():
        path=dest/f'seed{seed}.npz'
        if path.exists():raise RuntimeError('Placebo stream already sealed; do not redraw')
        z,idx=surrogate(library,size,seed);np.savez(path,z=z,library_indices=idx,library=library)
        records.append(dict(seed=seed,mean_block_weeks=L,sha256=sha(path),train_rows=len(library),deployment_rows=len(test),
            library=sequence_description(library),surrogate_training=sequence_description(z[:len(library)]),surrogate_deployment=sequence_description(z[len(library):]),
            actual_deployment_z_read=False,paired_arms=['Bp','BXp']))
    save(dest/'MANIFEST.json',dict(streams=records,construction='training-only library stationary blocks; independent named RNG; no yearly reseed',
        library_sha256=sha(OUT/'final_hmm/inputs.npz'),size=size,created_utc=utc()))
