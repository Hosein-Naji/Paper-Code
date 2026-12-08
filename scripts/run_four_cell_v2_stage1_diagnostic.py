"""Run only the permitted four-candidate Stage-1 development diagnostic."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.four_cell_v2_diagnostic import (DEFAULT_CONFIG, fit_stage1_candidate,
    load_causal_macro, load_development_data, load_diagnostic_config, write_manifest)


def clean_json(value):
    if isinstance(value,dict): return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean_json(v) for v in value]
    if isinstance(value,(np.integer,)): return int(value)
    if isinstance(value,(np.floating,)): return None if not np.isfinite(value) else float(value)
    return value


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default=str(DEFAULT_CONFIG)); args=ap.parse_args()
    cfg=load_diagnostic_config(args.config); root=ROOT/cfg["paths"]["artifact_root"]; root.mkdir(parents=True,exist_ok=True)
    tracemalloc.start(); started=time.perf_counter()
    d=load_development_data(); vw=pd.concat([d["vw_train"],d["vw_validation"]]); factors=pd.concat([d["factors_train"],d["factors_validation"]])
    macro,macro_meta=load_causal_macro(vw.index,args.config)
    results={"schema":"four_cell_v2_stage1_diagnostic/v1","development_only":True,"hard_max_date":"2018-12-31",
             "macro":macro_meta,"candidates":{},"failures":[]}
    underlyings={"ff_market":factors["market_total_return"],"industry_book":vw.mean(axis=1)}
    for uname,series in underlyings.items():
        for freq in cfg["stage1"]["detector_frequencies"]:
            key=f"{uname}__{freq}"; t0=time.perf_counter()
            try:
                fitted=fit_stage1_candidate(series,vw,macro,freq,cfg)
                post=fitted.pop("posterior_frame"); post.to_parquet(root/f"{key}_posterior_term_structure.parquet")
                fitted["runtime_seconds"]=time.perf_counter()-t0; results["candidates"][key]=fitted
            except Exception as exc:
                failure={"candidate":key,"error":f"{type(exc).__name__}: {exc}","runtime_seconds":time.perf_counter()-t0}
                results["failures"].append(failure); results["candidates"][key]={"failure":failure["error"]}
    # Frozen transparent rank: mean ranks of Brier, log loss, QLIKE at both horizons; failures last.
    successful=[]
    for k,v in results["candidates"].items():
        if "failure" in v: continue
        state_var=np.asarray(v["state_realized_variance_ordered"]); occ=np.asarray(v["train_states"]["occupancy"])
        validity={"all_states_training_occupancy_at_least_0.05":bool(np.all(occ>=.05)),
                  "strict_volatility_order":bool(np.all(np.diff(state_var)>0)),
                  "adjacent_volatility_ratio_at_least_1.10":bool(np.all(state_var[1:]/state_var[:-1]>=1.10)),
                  "all_restarts_finite":bool(all(r["failure"] is None and np.isfinite(r["training_loglik"]) for r in v["restarts"]))}
        validity["eligible"]=bool(all(validity.values())); v["state_validity_gate"]=validity
        if validity["eligible"]: successful.append(k)
    metrics=[]
    for k in successful:
        v=results["candidates"][k]
        row={"candidate":k}
        for h in ("h1","h2"):
            for m in ("brier","log_loss","qlike"):
                row[f"{h}_{m}"]=v["horizons"][h][m]
        metrics.append(row)
    if metrics:
        rank=pd.DataFrame(metrics).set_index("candidate"); rank_values=rank.rank(method="average"); rank["average_rank"]=rank_values.mean(axis=1)
        rank=rank.sort_values("average_rank"); rank.to_csv(root/"stage1_candidate_ranking.csv")
        results["ranking_rule"]="first require occupancy/order/separation/numerical gates; then mean rank of validation Brier, log loss, and QLIKE at h1/h2; lower is better"
        results["provisional_recommendation"]=rank.index[0]
    _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    results["runtime"]={"total_seconds":time.perf_counter()-started,"python_peak_tracemalloc_mb":peak/1048576}
    out=root/"stage1_results.json"; out.write_text(json.dumps(clean_json(results),indent=2,sort_keys=True),encoding="utf-8")
    sources=[Path(args.config),ROOT/"src/four_cell_v2_diagnostic.py",Path(__file__),out]
    sources += sorted((ROOT/cfg["paths"]["macro_raw"]).glob("*.csv"))
    sources += sorted(root.glob("*.parquet"))+([root/"stage1_candidate_ranking.csv"] if (root/"stage1_candidate_ranking.csv").exists() else [])
    write_manifest(sources,root/"diagnostic_manifest.json",{"latest_permitted_return_date_accessed":"2018-12-31"})
    print(json.dumps({"result":str(out),"candidates":list(results["candidates"]),"failures":results["failures"],"runtime":results["runtime"]},indent=2))

if __name__=="__main__": main()
