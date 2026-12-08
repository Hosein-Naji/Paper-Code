import pathlib,json,hashlib,datetime,os
ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/foundation_completion_20261024'
OLD=ROOT/'outputs/foundation_revision_20261024'
CODE=pathlib.Path(__file__).parent
SCHEMA='foundation_completion_20261024/v1'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if hasattr(x,'tolist'):return clean(x.tolist())
 if isinstance(x,float):
  import math
  return x if math.isfinite(x) else None
 return x
def save(p,x):pathlib.Path(p).parent.mkdir(parents=True,exist_ok=True);pathlib.Path(p).write_text(json.dumps(clean(x),indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8'))
def code_hashes():return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in CODE.glob('*.py')}
def amendment(name,reason,settings):
 p=OUT/'amendments'/f'{name}.json'
 if p.exists():raise RuntimeError('Amendment already sealed')
 save(p,{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'reason':reason,'settings':settings,'code_hashes':code_hashes(),'base_manifest':sha(OUT/'WO005_MANIFEST.json')})
def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'WO005_MANIFEST.json').exists():raise RuntimeError('Manifest already exists; preserve it')
 protected=set(read(OLD/'SOURCE_HASHES_BEFORE.json'))
 for parent in [OLD,ROOT/'experiments/foundation_revision_20261024',ROOT/'revision_roadmap']:
  protected.update(str(p.relative_to(ROOT)).replace('\\','/') for p in parent.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 hashes={p:sha(ROOT/p) for p in sorted(protected)};save(OUT/'SOURCE_HASHES_BEFORE.json',hashes)
 save(OUT/'WO005_MANIFEST.json',{'schema':SCHEMA,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'choices':{'A_G':'inherited accepted','H':'undecided; no history RL comparison','I':'I1 fitted training representations; frozen parameters after cutoff','J':'J1 conditional volatility-targeted risky minimum variance candidate','K':'one contiguous test example 2020-01-01..2026-06-30; endpoints provisional'},'diagnostic_boundary':'2018-12-31','source_reference':'C2004 sealed WO004 arrays; no rebuild','inherited_data':read(OLD/'NUMERICAL_SEAL.json')['data']['input_hashes'],'inherited_models':{r['job_id']:r['model_sha256'] for r in read(OLD/'POSTFIT_CHECKS.json')['rows']},'code_hashes':code_hashes(),'protected_count':len(hashes),'budgets':{'SAC_attempts':10,'SAC_seconds':2700,'SAC_max_transitions':1200,'SAC_max_physical_updates':250,'same_failure_max_retries':2,'HMM_fits':16,'HMM_seconds':1800,'HMM_per_fit_seconds':180,'conventional_paths':10,'conventional_seconds':1200,'source_seconds':3600},'SAC':{'model':'C2004_D2_baseline_seed11','arms':['B','Bz','BX','BXz'],'seed':11,'device':'cpu','gamma':.99,'warmup':512,'batch':256,'main_updates':200,'B_resume_checkpoint_update':200,'resume_cycles_per_branch':10,'physical_B_updates':220,'resume_tolerance':0.,'teacher':False,'fixed_other_learning_config':'WO004 LearningConfig unchanged'},'HMM':{'first':'independent saved-object log forward/backward diagnosis; no new fits yet','possible_remedy':'one symmetric Dirichlet MAP alpha1.5, counts+.5 each cell, only if diagnosis warrants; amendment before fit','fixed_jobs':'same two folds, baseline/delay, seeds11/23','max_iterations':200,'tol_absolute_objective':1e-5,'no_transition_floor':True},'conventional':{'design':'risky-shape long-only GMV plus common training-calibrated volatility target exposure; excess holding-return covariance','outer_rolling_state':[.75,.25],'state_shrinkage':[.75,.25],'rolling_intervals':52,'target':'median training-only trailing matched fully-invested C0 forecast standard deviation','retention_full_weight_L1':.02,'variants':['original_restricted_C0','matched_fully_invested_C0','cash_C0','cash_C1','cash_Cmean'],'run_gate':'regime usability; no more than five per fold','selection':'solver/date/economic coherence, training support and robustness, never Sharpe ranking'},'success_rules':{'learning':'all arms >=200 complete actor/critic/temperature cycles; B two separate saved/uninterrupted 10-cycle branches state/loss equality; valid financial state and memory/runtime','regime':'arithmetic correct; converged valid objective; training risk separation/effective support; transitions allow recovery; no single imposed nonzero-exit pass; all adverse D1 retained','conventional':'feasible PSD/KKT accurate, own accounting, exact horizon/cash units, fair constraints and responsiveness; no overlay grid','source':'coverage-only after2018, provenance/overlap; no beliefs/features/performance after2018'},'prohibited':'full teacher/RL/PPO/TD3 training, final-period beliefs/performance, history/grid search, manuscript/shared/historical overwrite'})
 print('Sealed WO005 manifest and',len(hashes),'protected files')
