import os,sys,pathlib,json,time,subprocess,datetime,hashlib
from .contracts import ARMS
from .prepare import digest

def run_smokes(root,out):
 assert json.loads((out/'ACCEPTANCE_TESTS.json').read_text())['passed'];assert json.loads((out/'POSTFIT_CHECKS.json').read_text())['passed']
 rows=json.loads((out/'HMM_DIAGNOSTICS.json').read_text());r=next(r for r in rows if r['job_id']=='C2004_D2_baseline_seed11');assert r['active_integration_allowed'],'Use synthetic fixtures if real source/model integration blocked'
 reg=out/'SMOKE_ATTEMPTS.json';assert not reg.exists(),'All attempted smoke runs count; no restarts';records=[];start=time.perf_counter()
 for arm in ARMS:
  if time.perf_counter()-start>=1200:break
  row={'arm':arm,'seed':11,'attempt':len(records)+1,'status':'started','started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};records.append(row);reg.write_text(json.dumps(records,indent=2),encoding='utf-8');t=time.perf_counter()
  try:
   p=subprocess.run([sys.executable,'-B','-m','experiments.foundation_revision_20261024.smoke_worker',str(root),str(out),arm],cwd=root,capture_output=True,text=True,timeout=1200-(time.perf_counter()-start));(out/f'smoke_{arm}_stdout.log').write_text(p.stdout,encoding='utf-8');(out/f'smoke_{arm}_stderr.log').write_text(p.stderr,encoding='utf-8');row.update(status='completed' if p.returncode==0 else 'failed',exit_code=p.returncode)
  except subprocess.TimeoutExpired as e:row.update(status='timeout',error=str(e))
  row['wall_seconds']=time.perf_counter()-t;reg.write_text(json.dumps(records,indent=2),encoding='utf-8');print(json.dumps(row),flush=True)
 (out/'SMOKE_WALL_RECORD.json').write_text(json.dumps({'attempts':len(records),'wall_seconds':time.perf_counter()-start,'teacher_fits':0,'engineering_only':True},indent=2),encoding='utf-8')
