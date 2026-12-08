"""Create the preparation artifact manifest; no learning imports."""
from __future__ import annotations
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
_ROOT=Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:sys.path.insert(0,str(_ROOT))
from experiments.final_rl_bakeoff.core import OUT,ROOT,digest

def main():
    names=["config_registry.json","reward_audit.json","reward_calibration.json","entropy_audit.json",
           "episode_semantics_audit.json","initial_state_plan.json","feature_schema.json","feature_audit.json",
           "seed_pairing_plan.json","selection_rule.json","benchmark_lock.json","integrity_audit.json",
           "test_results.json","commands.ps1","stage1_signal_weekly.csv","base_feature_block_B.csv","compact_feature_block.csv"]
    report=ROOT/"docs/final_rl_bakeoff_preparation_report.md"
    missing=[n for n in names if not (OUT/n).is_file()]
    if missing or not report.is_file():raise FileNotFoundError(f"missing preparation artifacts: {missing}")
    tests=json.loads((OUT/"test_results.json").read_text(encoding="utf-8"));integrity=json.loads((OUT/"integrity_audit.json").read_text(encoding="utf-8"))
    if tests["status"]!="pass" or integrity["status"]!="pass":raise ValueError("preparation is not finalizable")
    value={"schema":"final_rl_bakeoff_artifact_manifest/v1","status":"prepared_no_RL_executed","created_utc":datetime.now(timezone.utc).isoformat(),
           "canonical_project_root":str(ROOT),"hard_max_date":"2018-12-31","rl_training_executed":False,"learned_policy_evaluated":False,
           "tests":{"passed":tests["passed"],"total":tests["total"]},
           "artifacts":{n:{"sha256":digest(OUT/n),"bytes":(OUT/n).stat().st_size} for n in names},
           "report":{"path":"docs/final_rl_bakeoff_preparation_report.md","sha256":digest(report),"bytes":report.stat().st_size}}
    p=OUT/"artifact_manifest.json";tmp=p.with_suffix(".json.tmp");tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n",encoding="utf-8");tmp.replace(p)
    print(json.dumps({"status":value["status"],"artifacts":len(names),"tests":value["tests"]},indent=2))
if __name__=="__main__":main()
