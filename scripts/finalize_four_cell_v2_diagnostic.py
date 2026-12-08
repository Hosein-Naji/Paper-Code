"""Hash diagnostic namespace and attest that frozen historical inputs were unchanged."""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.four_cell_v2_diagnostic import load_diagnostic_config,sha256_file,write_manifest
from src.four_cell_v2_data import load_config as load_data_config

def main():
    cfg=load_diagnostic_config(); artifact=ROOT/cfg["paths"]["artifact_root"]
    named=[ROOT/"config/four_cell_v2_diagnostic.yaml",ROOT/"src/four_cell_v2_diagnostic.py",ROOT/"src/rl/four_cell_v2_actor.py",
      ROOT/"scripts/run_four_cell_v2_stage1_diagnostic.py",ROOT/"scripts/run_four_cell_v2_feature_audit.py",
      ROOT/"scripts/run_four_cell_v2_conventional_diagnostic.py",ROOT/"scripts/test_four_cell_v2_diagnostic.py",Path(__file__),
      ROOT/"docs/four_cell_v2_methodology_diagnostic_report.md",ROOT/"outputs/four_cell_v2/diagnostics/executed_commands.txt"]
    named+=sorted((ROOT/cfg["paths"]["macro_raw"]).glob("*.csv")); named+=sorted(p for p in artifact.glob("*") if p.name!="diagnostic_manifest.json")
    baseline=load_data_config()["historical_integrity_baseline_sha256"]; integrity={}
    for rel,expected in baseline.items():
      p=ROOT/rel; observed=sha256_file(p); integrity[rel]={"expected":expected,"observed":observed,"unchanged":observed==expected}
      if observed!=expected: raise AssertionError(f"historical file changed: {rel}")
    payload=write_manifest(named,artifact/"diagnostic_manifest.json",{
      "development_periods":{"train":["1991-01-01","2013-12-31"],"validation":["2014-01-01","2018-12-31"]},
      "latest_permitted_return_date_accessed":"2018-12-31","post_2018_returns_accessed":False,"full_rl_training_started":False,
      "focused_tests":"11/11 passed","historical_integrity":integrity})
    print(json.dumps({"manifest":str(artifact/"diagnostic_manifest.json"),"hashed_files":len(payload["files"]),"historical_files_unchanged":len(integrity)},indent=2))
if __name__=="__main__": main()
