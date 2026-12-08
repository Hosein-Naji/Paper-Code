import pathlib,json,hashlib,subprocess,sys,time,datetime
import pandas as pd
from .data import build
from .prepare import digest

def build_data(root,out):
 m=json.loads((out/'WO004_MANIFEST.json').read_text());result=build(root,out/'data'/'C2004');d=out/'data'/'C2004'
 # Same eligibility for baseline/delayed counterpart, declared before any fit.
 for fold in ['D1','D2']:
  f=d/f'masks_{fold}.csv';masks=pd.read_csv(f);masks['common_eligible']=True;masks.loc[0,'common_eligible']=False;masks.loc[0,['train','train_label','development','development_label']]=False;masks.to_csv(f,index=False)
  result['masks'][fold]['sha256']=digest(f)
  row=next(r for r in result['counts'] if r['fold']==fold);row['common_fit_weeks']=int(masks.train.sum());row['common_RL_transitions']=row['common_fit_weeks']-1;row['common_full52_starts']=max(0,row['common_RL_transitions']-51);row['common_event_labels']=int(masks.train_label.sum())
  row['feasible_for_diagnostic']=row['common_fit_weeks']>=200 and row['common_full52_starts']>0
 pd.DataFrame(result['counts']).to_csv(d/'counts.csv',index=False)
 result['input_hashes']={p.name:digest(p) for p in d.iterdir() if p.is_file()};(out/'DATA_BUILD_RECORD.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

def run_hmm(root,out):
 assert json.loads((out/'ACCEPTANCE_TESTS.json').read_text())['passed'],'Deterministic checks required first'
 m=json.loads((out/'WO004_MANIFEST.json').read_text());data=json.loads((out/'DATA_BUILD_RECORD.json').read_text());assert all(r['feasible_for_diagnostic'] for r in data['counts']);reg=out/'HMM_ATTEMPTS.json';assert not reg.exists(),'No accidental HMM retries'
 seal={'manifest_sha256':digest(out/'WO004_MANIFEST.json'),'data':data,'code_hashes':{str(p.relative_to(root)).replace('\\','/'):digest(p) for p in (root/'experiments/foundation_revision_20261024').glob('*.py')},'sealed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};(out/'NUMERICAL_SEAL.json').write_text(json.dumps(seal,indent=2),encoding='utf-8');rows=[];start=time.perf_counter()
 for job in m['jobs']:
  elapsed=time.perf_counter()-start
  if elapsed>=1200 or len(rows)>=12:break
  row={'job_id':job['job_id'],'attempt':len(rows)+1,'status':'started','manifest_sha256':seal['manifest_sha256'],'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};rows.append(row);reg.write_text(json.dumps(rows,indent=2),encoding='utf-8');t=time.perf_counter()
  try:
   r=subprocess.run([sys.executable,'-B','-m','experiments.foundation_revision_20261024.worker',str(root),str(out),job['job_id']],cwd=root,capture_output=True,text=True,timeout=min(120,1200-elapsed));(out/(job['job_id']+'_stdout.log')).write_text(r.stdout,encoding='utf-8');(out/(job['job_id']+'_stderr.log')).write_text(r.stderr,encoding='utf-8');row.update(status='completed' if r.returncode==0 else 'failed',exit_code=r.returncode)
  except subprocess.TimeoutExpired as e:row.update(status='timeout',error=str(e))
  row['wall_seconds']=time.perf_counter()-t;reg.write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(row),flush=True)
 (out/'HMM_WALL_RECORD.json').write_text(json.dumps({'attempts':len(rows),'wall_seconds':time.perf_counter()-start,'unattempted':[j['job_id'] for j in m['jobs'] if j['job_id'] not in {r['job_id'] for r in rows}]},indent=2),encoding='utf-8')
