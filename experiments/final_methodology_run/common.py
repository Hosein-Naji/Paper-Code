from __future__ import annotations
import hashlib,json,os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"outputs/final_methodology_run"
DOC=ROOT/"docs/final_methodology_run_report.md"
SLEEVES=("NoDur","Durbl","Manuf","Enrgy","Chems","BusEq","Telcm","Utils","Shops","Hlth","Money","Other","VUSTX")
SEEDS=(11,23,47,59,71);ARMS=("R0","R1");STEPS=tuple(range(10000,100001,10000));ENSEMBLE=(80000,90000,100000)
TRAIN_START="1991-01-01";TRAIN_END="2013-12-31";VALID_START="2014-01-01";VALID_END="2018-12-31";TEST_START="2019-01-01";TEST_END="2025-12-31"
ACK="I_ACKNOWLEDGE_TEN_FRESH_Q0_TRAINING_JOBS_AND_FINAL_EVALUATION"

def digest(path:Path)->str:
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()

def rel(path:Path)->str:return path.resolve().relative_to(ROOT.resolve()).as_posix()
def read_json(path:Path):return json.loads(path.read_text(encoding="utf-8"))
def atomic_json(path:Path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
 tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=str)+"\n",encoding="utf-8");os.replace(tmp,path)
def atomic_text(path:Path,text:str):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(text,encoding="utf-8");os.replace(tmp,path)
def atomic_bytes(path:Path,value:bytes):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp");tmp.write_bytes(value);os.replace(tmp,path)

def jobs():return [{"job_id":f"Q0__{arm}__seed{seed}","configuration":"Q0_CORRECTED_CURRENT","arm":arm,"seed":seed,"status":"REGISTERED_FRESH"} for seed in SEEDS for arm in ARMS]

def verify_lock():
 lock=read_json(OUT/"configuration_lock.json");registry=read_json(OUT/"experiment_registry.json");sources=read_json(OUT/"source_manifest.json")
 seal=read_json(OUT/"pre_run_seal.json")
 for name in ("configuration_lock.json","experiment_registry.json","source_manifest.json","preparation_checks.json"):
  if digest(OUT/name)!=seal["sha256"][name]:raise RuntimeError(f"pre-run lock changed: {name}")
 for row in sources["files"]:
  p=ROOT/row["path"]
  if not p.is_file() or digest(p)!=row["sha256"]:raise RuntimeError(f"source changed: {row['path']}")
 if registry["jobs"]!=jobs() or registry.get("paired_seeds")!=list(SEEDS) or registry.get("total_gradient_updates")!=1000000:raise RuntimeError("five-seed ten-job registry drift")
 return lock,registry,sources
