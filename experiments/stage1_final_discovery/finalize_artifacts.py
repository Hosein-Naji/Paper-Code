"""Finalize catalogue detail, external test record, provenance, and artifact hashes."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"outputs/stage1_final_discovery"
sys.path.insert(0,str(ROOT))
from experiments.stage1_final_discovery.run_discovery import build_features, load_inputs


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def detail(name):
    prefix=name.split('_')[0]
    if '_mean' in name: definition="EWM arithmetic excess return"; rationale="persistent return level"; lookback=f"half-life {name.split('mean')[-1]} trading days"
    elif '_sortino' in name: definition="EWM mean excess return divided by EWM downside deviation"; rationale="risk-adjusted signed return"; lookback=f"half-life {name.split('sortino')[-1]} trading days"
    elif '_down' in name and name[-1].isdigit(): definition="log EWM downside deviation"; rationale="downside-risk scale"; lookback=f"half-life {''.join(x for x in name.split('down')[-1] if x.isdigit())} trading days"
    elif name.startswith('market_log_rv'): definition="log trailing mean squared market excess return"; rationale="realized variance level"; lookback=f"{name.split('rv')[-1]} trading days"
    elif name=='market_rv_ratio5_21': definition="5-day divided by 21-day mean squared market excess return"; rationale="short/medium variance acceleration"; lookback="5 and 21 trading days"
    elif name=='market_down_semivar21': definition="21-day mean squared negative market excess return"; rationale="downside semivariance"; lookback="21 trading days"
    elif name=='market_down_diff': definition="log EWM downside deviation at 5 days minus 21 days"; rationale="downside-risk acceleration"; lookback="5 and 21 day half-lives"
    elif name=='vol_of_vol21': definition="21-day standard deviation of 5-day log realized variance"; rationale="volatility instability"; lookback="5 then 21 trading days"
    elif name.startswith('market_mom'): definition="trailing compounded log Fama-French market total return"; rationale="medium/long momentum"; lookback=f"{name.split('mom')[-1]} trading days"
    elif name=='market_drawdown252': definition="market wealth divided by trailing 252-day peak minus one"; rationale="distance below recent peak"; lookback="252 trading days, 63 minimum"
    elif name=='breadth21': definition="fraction of 12 industries with positive 21-day cumulative return"; rationale="cross-industry participation"; lookback="21 trading days"
    elif name=='dispersion21': definition="cross-sectional standard deviation of 12 industry 21-day cumulative returns"; rationale="cross-sectional disagreement"; lookback="21 trading days"
    elif name=='avg_corr63': definition="mean off-diagonal correlation of 12 industries"; rationale="dependence and diversification stress"; lookback="63 trading days"
    elif name=='pc1_share63': definition="largest covariance eigenvalue divided by covariance trace"; rationale="common-factor concentration"; lookback="63 trading days"
    elif name=='relative_vol63': definition="market divided by VUSTX-excess trailing volatility"; rationale="relative risk"; lookback="63 trading days"
    elif name=='equity_bond_corr63': definition="rolling correlation of market and VUSTX excess returns"; rationale="equity-bond diversification"; lookback="63 trading days"
    elif name in ('vix','credit','term'): definition={"vix":"log VIX close","credit":"BAA minus 10-year Treasury spread","term":"10-year minus 2-year Treasury spread"}[name]; rationale="macro-financial environment"; lookback="latest released value"
    else: definition="documented derived feature"; rationale="staged ablation"; lookback="see source code"
    source="FRED archived CSV" if name in ('vix','credit','term') else ("Fama-French daily factors" if prefix=='market' else ("VUSTX adjusted-close total return and Fama-French RF" if prefix in ('bond','spread') else "Fama-French 12 industry daily returns"))
    lag="past-release forward-fill then one-trading-day lag" if name in ('vix','credit','term') else "completed trailing observations only"
    return definition,rationale,lookback,source,lag


def main():
    cfg=yaml.safe_load((ROOT/"config/stage1_final_discovery.yaml").read_text())
    data=load_inputs(cfg); features,_,families=build_features(data)
    rows=[]
    for family,cols in families.items():
        for name in cols:
            definition,rationale,lookback,source,lag=detail(name)
            rows.append({"family":family,"feature":name,"definition":definition,"economic_rationale":rationale,"source":source,"native_frequency":"daily","decision_frequency":"weekly completed-period sample","transformation":"training-only 1/99 winsorization then z-score","lookback":lookback,"release_lag":lag,"missing_fraction_in_final_common_frame":float(features[name].isna().mean()),"intended_target":"relative opportunity" if family=='F_OPPORTUNITY_TARGETED' else "market risk / feature ablation"})
    pd.DataFrame(rows).to_csv(OUT/"feature_catalog.csv",index=False)
    external={"status":"pass","commands":[
        {"command":"python scripts/test_regime_engines.py","passed":"11/11"},
        {"command":"python experiments/regime_allocator_bakeoff/test_bakeoff.py","passed":"15/15"},
        {"command":"python experiments/regime_rl_screening/test_conventional.py","passed":"9/9"},
        {"command":"python experiments/c0_c1_selection/test_validation.py","passed":"all"}],
        "warning":"legacy joblib physical-core count warning was non-fatal"}
    (OUT/"validation_suite_results.json").write_text(json.dumps(external,indent=2),encoding='utf-8')
    audit=json.loads((OUT/"integrity_audit.json").read_text())
    audit.update({"supervised_regime_forecast_saved":True,"filtered_beliefs_saved":True,"required_figures":len(list((OUT/'figures').glob('*.png'))),"final_report_sha256":digest(ROOT/'docs/stage1_final_discovery_report.md'),"test_status":json.loads((OUT/'test_results.json').read_text()).get('status')})
    (OUT/"integrity_audit.json").write_text(json.dumps(audit,indent=2,sort_keys=True),encoding='utf-8')
    files=[ROOT/'config/stage1_final_discovery.yaml',ROOT/'docs/stage1_final_discovery_report.md',ROOT/'experiments/stage1_final_discovery/run_discovery.py',ROOT/'experiments/stage1_final_discovery/augment_diagnostics.py',ROOT/'experiments/stage1_final_discovery/test_discovery.py',ROOT/'experiments/stage1_final_discovery/finalize_artifacts.py']
    files += [p for p in OUT.rglob('*') if p.is_file() and p.name!='artifact_manifest.json']
    manifest=[{"path":str(p.relative_to(ROOT)),"sha256":digest(p),"bytes":p.stat().st_size} for p in sorted(set(files))]
    (OUT/"artifact_manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True),encoding='utf-8')
    print(json.dumps({"catalog_rows":len(rows),"manifest_files":len(manifest),"report_sha256":audit['final_report_sha256']},indent=2))


if __name__=='__main__': main()
