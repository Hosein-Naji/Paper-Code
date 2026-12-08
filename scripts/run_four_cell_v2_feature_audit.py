from __future__ import annotations
import json,sys,time
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.four_cell_v2_diagnostic import *

def main():
    started=time.perf_counter(); cfg=load_diagnostic_config(); outroot=ROOT/cfg["paths"]["artifact_root"]; outroot.mkdir(parents=True,exist_ok=True)
    d=load_development_data(); vw=pd.concat([d["vw_train"],d["vw_validation"]]); factors=pd.concat([d["factors_train"],d["factors_validation"]]); market=factors["market_total_return"]
    candidates=build_common_market_features(vw,market); payload={"schema":"four_cell_v2_feature_audit/v1","hard_max_date":"2018-12-31","candidates":{}}
    for name,frame in candidates.items(): payload["candidates"][name]=feature_audit(frame,market)
    payload["runtime_seconds"]=time.perf_counter()-started
    path=outroot/"common_feature_audit.json"; path.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    print(json.dumps({"path":str(path),"runtime_seconds":payload["runtime_seconds"],"feature_counts":{k:len(v.columns)+13 for k,v in candidates.items()}},indent=2))
if __name__=="__main__": main()
