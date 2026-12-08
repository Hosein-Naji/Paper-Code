import datetime,os
from .common import *
from .data import Panel,source_hashes
from .teacher import target_definition
def preserve():
 files=set(read(F5/'SOURCE_HASHES_BEFORE.json'))
 for folder in [F5,ROOT/'experiments/foundation_completion_20261024',ROOT/'revision_roadmap']:
  files.update(str(p.relative_to(ROOT)).replace('\\','/') for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 return {n:sha(ROOT/n) for n in sorted(files)}
def prepare():
 OUT.mkdir(parents=True,exist_ok=True);path=OUT/'WO006_MANIFEST.json';sources=source_hashes();cfg=Config().dictionary()
 if path.exists():
  m=read(path)
  if m['sources']!=sources or m['config']!=cfg:raise ValueError('Prepared source/config changed; preserve manifest and resolve amendment')
  print('Existing manifest preserved; checking identities only. No training.',flush=True)
 else:
  save(OUT/'SOURCE_HASHES_BEFORE.json',preserve());save(path,{'schema':SCHEMA,'utc':utc(),'status':'PREPARED / NOT RUN','sources':sources,'config':cfg,'initial_code_hashes':code_hashes(),'matrix':jobs(),'arms':list(ARMS),'recipes':list(RECIPES),'paired_seeds':list(SEEDS),'HMM_seed':11,'accepted_model':str(MODEL.relative_to(ROOT)),'train_start':'2004-07-09','train_end':'2013-12-31','validation_start':'2014-01-01','validation_end':'2018-12-31','evaluation_dates_fixed':True,'logical_update_cap':800000,'active_seconds_cap':43200,'job_seconds_cap':5400,'checkpoints':list(CHECKPOINTS),'primary_checkpoint':50000,'metric':'compounded weekly net portfolio minus compounded weekly RF; sampleSD; sqrt52; complete calendar weeks only','partial_boundary_weeks':'whole-period wealth includes them; primary Sharpe excludes; normal holiday-shortened complete weeks retained','initialization':{'neutral_extra_obs_columns':'17:46 zero in actor/critic first layers, trainable; critic action columns60:74 preserved','teacher':{'epochs_max':800,'patience':40,'lr':.001,'weight_decay':.0001,'tail_dates_fraction':.18,'epsilon':.0001,'numerical_clone_gate':'tail latent MSE<.02; mean full-target L1<.05 and max<.10','no_regime_labels':True},'fresh_per_recipe_seed':True,'within_block_initial_states_identical':True},'preflight_limits':{'attempts':10,'transitions_total':12000,'updates_total':3000,'active_seconds':1200,'transitions_per_attempt':1200,'updates_per_attempt':300,'same_failure_max_retries':2},'preflight_overrides':engineering_config().dictionary(),'resume_tolerance':0.,'selection':'50k fixed, intermediate diagnostic only; no recipe/performance selection automatic','prohibited':'2019 fit, final test, extra history, prior search, ensemble, scientific retries, packages, manuscript','stop_rules':'shared failure stops queue; no auto reseed/retry or budget extension; graceful stop checkpoints; abrupt loss conservative reservations; completed files checked before skip'})
  save(OUT/'PILOT_REGISTRY.json',{'schema':SCHEMA,'utc':utc(),'jobs':jobs(),'blocks':4,'logical_update_cap':800000,'status':'NOT_RUN'})
 panel=Panel();checks=panel.verify();save(OUT/'DATA_IDENTITY_CHECKS.json',checks)
 if not (OUT/'TEACHER_EXPERT.json').exists():save(OUT/'TEACHER_EXPERT.json',target_definition())
 # Seal only before pilot starts. A code repair creates a preserved amendment,
 # and invalidates old preflight approval until numerical-independent review.
 seal={'schema':SCHEMA,'code_hashes':code_hashes(),'sources':sources,'manifest_sha256':sha(path),'expert_sha256':sha(OUT/'TEACHER_EXPERT.json'),'config':cfg}
 sealfile=OUT/'RUNTIME_SEAL.json'
 if sealfile.exists() and read(sealfile)!=seal:
  if (OUT/'pilot').exists() and any((OUT/'pilot').iterdir()):raise ValueError('Pilot already has artifacts; code reseal forbidden')
  archive=OUT/'seal_history';archive.mkdir(exist_ok=True);n=len(list(archive.glob('*.json')))+1;save(archive/f'seal_{n:02d}.json',read(sealfile));save(OUT/'amendments'/f'preparation_code_{n:02d}.json',{'utc':utc(),'previous_seal':sha(sealfile),'new_seal':seal,'reason':'Preparation implementation/verification repair; no substantive pilot runs'})
 save(sealfile,seal);save(OUT/'PREPARATION_STATE.json',{'status':'PREPARED / NOT RUN','data_checks_passed':True,'long_jobs_started':0,'utc':utc()});print(json.dumps({'status':'PREPARED / NOT RUN','jobs':16,'accepted_MAP_data_checks':checks['passed'],'no_teacher_or_RL_fit':True}))
def verify_seal():
 m=read(OUT/'RUNTIME_SEAL.json')
 current=code_hashes()
 if m['code_hashes']!=current:
  # Keep learned-object identities and the original numerical seal intact.
  # A separately recorded, exact-hash IO repair is the only allowed overlay.
  amendment=read(OUT/'IO_REPAIR.json')
  allowed={'experiments/rl_development_20261024/'+n for n in ('common.py','agent.py','prepare.py')}
  changed={n for n in set(m['code_hashes'])|set(current) if m['code_hashes'].get(n)!=current.get(n)}
  checkpath=OUT/'atomic_io_repair_20261025/IO_TEST_RESULTS.json'
  if amendment.get('kind')!='bounded_windows_atomic_replace_v1' or amendment.get('base_seal_sha256')!=sha(OUT/'RUNTIME_SEAL.json') or amendment.get('base_code_hashes')!=m['code_hashes'] or amendment.get('effective_code_hashes')!=current or changed!=allowed or amendment.get('verification_sha256')!=sha(checkpath) or not read(checkpath).get('passed'):raise ValueError('Unverified code change; only the recorded, tested atomic-IO overlay is permitted')
 if m['sources']!=source_hashes() or m['manifest_sha256']!=sha(OUT/'WO006_MANIFEST.json') or m['expert_sha256']!=sha(OUT/'TEACHER_EXPERT.json') or m['config']!=Config().dictionary():raise ValueError('Sealed source/config changed; stop for diagnosis, never silently migrate')
 return m
