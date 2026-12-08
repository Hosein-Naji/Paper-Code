"""Reproducible adoption of old partials; final seal and Desktop handoff."""
import shutil
import sys
import zipfile
import torch  # Required before the Phase-A pandas read on this Windows runtime.
from .common import *

def stage():
    verify_parent();RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'BUDGET.json').exists():raise RuntimeError('Do not reprepare a launched WO011 campaign')
    records=[]
    for j in (job('D3',23,'BXz'),job('D1',47,'B')):
        original=OUT/'jobs'/j['job_id'];backup=RUN/'inherited_backups'/j['job_id'];dest=folder(j)
        backup.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
        pointer=read(original/'LATEST.json');names=['LATEST.json','IDENTITY.json','JOB_STATUS.json']
        names += [r['file'] for r in pointer['history']]+[p.name for p in original.glob('actor_*.pt')]
        files={}
        for n in names:
            source=original/n;h=sha(source)
            for root in (backup,dest):
                target=root/n;target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():
                    if sha(target)!=h:raise ValueError('Inherited copy differs')
                else:shutil.copy2(source,target)
                if sha(target)!=h:raise ValueError('Inherited copy failed')
            files[n]=h
        record=dict(job=j,source=str(original),files=files,identity_unchanged=True,CPU_backend_preserved=True)
        save(dest/'INHERITED.json',record);save(backup/'INHERITED.json',record);records.append(record)
    save(RUN/'INHERITED_MANIFEST.json',dict(jobs=records,original_partial_directories_remain_read_only=True,utc=utc()))
    print('Two partial checkpoints copied and hash-verified; originals preserved',flush=True)

def prepare():
    verify_parent()
    if (RUN/'BUDGET.json').exists():raise RuntimeError('Do not reprepare an active or previously launched WO011 campaign')
    for name in ('PREFLIGHT.json','CONTROL_PREFLIGHT.json','REPORTER_PREFLIGHT.json'):
        if not read(RUN/'qualification'/name)['passed']:raise ValueError('Qualification incomplete: '+name)
    bench=read(RUN/'benchmark/RESULT.json')
    if not bench['passed']:raise ValueError('Mixed worker pool did not pass resource gates')
    if read(RUN/'phase_a/STATUS.json')['status']!='COMPLETE':raise ValueError('PhaseA incomplete')
    design=dict(fallback='tier4_composite',fallback_authority='WO011 explicitly requests best-candidate promotion even if success tiers fail; unprovided fallback formula uses disclosed Tier1 composite as a routine implementation choice, not a user-confirmed success criterion',
        D4_CORE=dict(features='exact_D1',z='exact_original_WO009',reward='D3_excess_downside',residual='D3_actor_exposure_and_critic_z_times_exposure',half_L2_lambda=1e-4,X_macro='retained; no PhaseA-driven additional feature pruning'),
        optional_second_design=False,optional_seeds_83_97=False,seed_extension=list(FIVE),worker_slots=['cuda:0','cpu','cpu'],
        backend_rule='all inherited groups CPU; fresh D3seed47CUDA; D4_COREinitial3seedsCPU; fresh seed59CUDA and seed71CPU, identical across all arms',
        screen_order='D3s23BXz partial first, D1s47B partial second; other B1 work prioritized; independent CoreCPU jobs fill spare CPU slots while GPU completes B1',
        extension_order='genuine seed59/71 jobs precede placebos within each backend; compatible spare slots may work on placebos while genuine jobs on other backend finish',
        duration_seconds=12600,report_reserve_seconds=900,clock_start='first substantive user terminal launch; bounded preparation/PhaseA timed separately')
    save(RUN/'DESIGN.json',design)
    # Confirm no original WO009 content changed; write verification here only.
    protected=read(OUT/'PROTECTED_HASH_BASELINE.json');bad=[n for n,h in protected.items() if sha(ROOT/n)!=h]
    if bad:raise ValueError('Protected WO009 changed: '+str(bad[:3]))
    save(RUN/'ORIGINAL_PROTECTION.json',dict(passed=True,hashes_verified=len(protected),changes=bad,utc=utc()))
    c=[w['cycles_per_second'] for w in bench['workers'] if w['device']=='cpu'];gpu=next(w['cycles_per_second'] for w in bench['workers'] if w['device']=='cuda:0');cpu=sum(c)
    screen=max(472931/cpu,120000/gpu)
    estimates=dict(CPU_pool_cycles_per_second=cpu,CUDA_cycles_per_second=gpu,total_pool_cycles_per_second=cpu+gpu,
        phaseB_new_cycles=592931,phaseB_new_interactions=687931,phaseB_new_optimizer_steps=1778793,
        phaseB_GPU_cycles=120000,phaseB_CPU_cycles=472931,phaseB_raw_seconds=screen,phaseB_80percent_rate_seconds=screen/.8,
        phaseC_new_jobs=18,phaseC_new_cycles=540000,phaseC_raw_seconds_other=max(360000/cpu,180000/gpu),phaseC_raw_seconds_if_D3=max(300000/cpu,240000/gpu),
        preparation_compute_seconds=read(RUN/'phase_a/TIME.json')['sessions'][0]['seconds']+read(RUN/'qualification/PREFLIGHT.json')['seconds']+bench['seconds']+read(RUN/'qualification/REPORTER_PREFLIGHT.json')['seconds'],
        total_hard_seconds=12600,training_seconds=11700,report_reserve_seconds=900,
        caution='Critical-path estimate respects frozen seed-group backends. Warmup, I/O, evaluation, sustained thermals and resource waits add uncertainty. Full placebo completion may not fit; cap is never extended.')
    save(RUN/'RUNTIME_ESTIMATES.json',estimates)
    inputs=[OUT/'SOURCE_WO011.md',OUT/'PREPARATION_RELEASE.json',OUT/'PHASE_A_CLEAN_X_COUNTERFACTUALS.csv',RUN/'phase_a/ALL_270_LEVELS.csv',RUN/'phase_a/STATUS.json',
        RUN/'DESIGN.json',RUN/'benchmark/RESULT.json',RUN/'qualification/PREFLIGHT.json',RUN/'qualification/CONTROL_PREFLIGHT.json',RUN/'qualification/REPORTER_PREFLIGHT.json',RUN/'INHERITED_MANIFEST.json']
    for p in (RUN/'inherited_backups').rglob('*'):
        if p.is_file():inputs.append(p)
    release=dict(schema='WO011/v1',utc=utc(),parent_runtime_release=sha(OUT/'PREPARATION_RELEASE.json'),
        code={p.relative_to(ROOT).as_posix():sha(p) for p in CODE.glob('*.py')},inputs={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        runtime=read(OUT/'PREPARATION_RELEASE.json')['runtime'],scientific_role='outcome-directed exploratory search; new seeds do not erase test inspection')
    if (RUN/'RELEASE.json').exists():save(RUN/('RELEASE_PRIOR_'+sha(RUN/'RELEASE.json')[:16]+'.json'),read(RUN/'RELEASE.json'))
    save(RUN/'RELEASE.json',release)
    a=pd_read_phase_a();important=a.loc[(a['mode']=='time_only')&(a.policy=='33000_41000_50000')]
    command="& 'C:\\Program Files\\Python312\\python.exe' -B -m experiments.diagnostic_rescue_20261029.wo011"
    lines=['# WO-011 preparation report — 30 October 2026','',
        '**Ready for user launch. No real-data RL updates were executed during preparation.** Phase A is complete; Phase B/C remain unrun. The new continuation has its own linked release and global budget, while all sealed WO-010 top-level code, fifteen completed jobs, two original partial folders and WO-009 remain preserved.','',
        '## What is prepared','',
        '- The old two-hour local cutoff is removed from this launcher. One 12,600-second deadline begins at your first substantive command, with the last 900 seconds reserved for evidence generation. Resume never resets the clock; downtime counts.\n- The controller retains its last telemetry reading. It pauses at 88% host RAM usage or at/below 1.8 GB available, and at 80°C GPU temperature; a low-memory/thermal reading remains authoritative until refreshed.\n- Fixed capacity is one RTX4050 CUDA worker plus two single-thread CPU workers. Existing CPU trajectories stay on CPU. Fresh whole arm/seed groups have declared backend assignments, so matched arms are not split between devices.\n- D4_CORE uses the exact original z and exact D1 feature map, plus D3 excess-downside utility/residuals and selective X L2. It is independent of the failed smoother gate. Macro features are retained in its cleaned BX block.','',
        '## Phase A measured findings','',
        f'Completed **270 frozen-policy cases** and **81 interval rows** (three contrasts × nine mask/horizon cases × three modes) in **{read(RUN/"phase_a/TIME.json")["sessions"][0]["seconds"]:.1f} seconds**. Twenty macro-only ensemble paths were reused from WO-010. No training or HMM fitting occurred. The fixed original ensemble gives:','',important[['mask','contrast','mean','positive','low','high']].to_markdown(index=False,floatfmt='.6f'),'',
        'Intervals above are 10,000-draw L13 time-only percentile intervals; joint and seed-only rows are retained too. The macro+mean21 deletion is a favorable frozen-policy sensitivity in this sample, not an identified optimal retrained feature set or a new untouched-test result. D4_CORE is intentionally fixed to the work order’s permitted exact-D1 option rather than adding another outcome-selected feature package.','',
        '## Launch','',
        '```powershell',"Set-Location -LiteralPath 'E:\\TeIAS\\Term 4+\\RA\\Final 4'",command+' run','```','',
        'Use this **WO011** module, rather than the old WO010 `resume` command. This command first completes the inherited D3/23/BXz and D1/47/B partials, completes the other seed47 jobs, runs twelve D4_CORE jobs, ranks all 24 complete candidate panels and extends one selected design to five genuine seeds plus available paired placebos. Compatible independent Core jobs may fill spare CPU slots while the GPU finishes prior-screen work. Genuine extension jobs precede placebos in each backend’s queue.','',
        '## Stop, verify and resume','',
        'Press **Ctrl+C once**, wait until the terminal prompt returns, then verify that all workers have saved:','',
        '```powershell',command+' verify-stop','```','',
        'Resume from the project directory:','', '```powershell',command+' resume','```','',
        'The 3.5-hour deadline continues while stopped. A hard power loss can lose uncommitted work since the last periodic checkpoint; normal graceful stopping preserves completed transitions and optimizer state. Worker startup interruption is handled as a pause, not a failed learner. Do not close PowerShell while it is committing state.','',
        'Status and Markdown-only report recovery:','', '```powershell',command+' status',command+' report','```','',
        '## Scope and selection','',
        'Screen completion target: 36 trajectories, including fifteen reused complete WO-010 jobs, two resumed copies and nineteen fresh jobs. All three designs have seeds11/23/47 × B/Bz/BX/BXz and eight horizon/ensemble policies, or288paths. Phase B has592,931new cycles remaining. Only the selected design receives the eight fresh genuine seed59/71 jobs and ten placebo jobs, or540,000additional cycles. All three designs receive complete three-seed tables; only the selected design can receive a five-seed table. Missing panels remain explicit.','',
        'Tier1/Tier2/Tier3 thresholds and scores match WO-011. The work order asks for promotion even when none succeeds, but leaves that fallback formula unspecified. This package records **Tier4 = highest Tier1 composite among complete finite candidates**, with deterministic lexical ties. That is a disclosed implementation assumption for the guaranteed-promotion instruction, not a user-confirmed success threshold. Tier4 is always labelled unsuccessful. No incomplete three-seed grid is promoted. Optional second designs and extra seeds83/97 are omitted.','',
        '## Qualification and runtime','',
        f'The representative mixed-pool test measured **{cpu+gpu:.2f} cycles/s** combined: CUDA **{gpu:.2f}**, two CPU workers **{cpu:.2f}**. It used35,000prefilled synthetic replay rows, capacity105,000, batch256 and52-decision chunks. Peak observed host RAM was **{bench["max_memory_percent"]:.1f}%**, minimum available RAM **{bench["min_available_bytes"]/1e9:.3f} GB**, and maximum GPU temperature **{bench["max_gpu_temperature"]:.1f}°C**.','',
        f'Backend-aware Phase-B critical-path projection is **{screen/60:.1f} minutes raw**, or **{screen/.8/60:.1f} minutes at80% measured throughput**, before unmodeled overhead. The selected extension projects approximately **{estimates["phaseC_raw_seconds_other"]/60:.1f} raw minutes**, or **{estimates["phaseC_raw_seconds_if_D3"]/60:.1f} if D3 wins**, because its already-CUDA seed47 placebo pair adds GPU work. The conservative whole-run projection can exceed3.5hours, especially for D3. The hard cap takes precedence: genuine five-seed completion is prioritized, incomplete placebos are disclosed, and no extra time or reduced seed panel is silently declared complete.','',
        'Fresh-process D4_CORE CPU and CUDA interrupted/resumed numerical states matched exactly, including wrapped replay, named RNG, optimizers, temperature, targets and account cursor. The two real partials restored fully with **zero** real-data steps. Shared observation maps, exact original z, selective-L2 gradient, resource-reading cache, budget non-reset, promotion tiers, phase-A manifests and pending-next-close evaluator recovery all passed. The new reporter reproduced **216** original bootstrap endpoints with **zero difference**, without new actor rollouts.','',
        '## Boundaries and outputs','',
        'Canonical state and preparation evidence: `outputs/diagnostic_rescue_20261029/wo011_20261030/`. Final tables/figures: `outputs/diagnostic_rescue_20261029/final_rescue_package/`. Main report: `outputs/diagnostic_rescue_20261029/WO-011_COMPLETE_RESCUE_REPORT.md`. Phase-A table: `PHASE_A_CLEAN_X_COUNTERFACTUALS.csv` at the same output root.','',
        'No guaranteed economic rescue is claimed. The prior two-seed gains, masked-input counterfactuals and new outcome-selected tiers are exploratory. The original adverse WO-009 result remains. Bootstrap intervals condition on the fitted/trained/selected systems and omit search uncertainty. If five genuine seeds finish before placebo pairs, genuine and placebo inference use separate common-seed sets with their actual counts.','']
    text='\n'.join(lines)
    for a,b in [('seeds11/23/47','seeds 11/23/47'),('or288paths','or 288 paths'),('has592,931new','has 592,931 new'),('or540,000additional','or 540,000 additional'),('seeds83/97','seeds 83/97'),('used35,000prefilled','used 35,000 prefilled'),('capacity105,000','capacity 105,000'),('batch256','batch 256'),('and52-decision','and 52-decision'),('at80%','at 80%'),('exceed3.5hours','exceed 3.5 hours')]:text=text.replace(a,b)
    atomic(OUT/'WO-011_PREPARATION_REPORT_20261030.md',text.encode('utf8'))
    from .reporting import report
    report();verify()
    print(__import__('json').dumps(dict(prepared=True,phase_A_complete=True,real_RL_updates_executed=0,selected_pool=bench['slots'],phase_B_new_cycles=592931,release=sha(RUN/'RELEASE.json')),indent=2))

def pd_read_phase_a():
    import pandas as pd
    return pd.read_csv(OUT/'PHASE_A_CLEAN_X_COUNTERFACTUALS.csv')

def deliver(desktop=False):
    verify();files={}
    for p in CODE.glob('*.py'):files['code/'+p.name]=p
    for name in ('WO-011_PREPARATION_REPORT_20261030.md','WO-011_COMPLETE_RESCUE_REPORT.md','PHASE_A_CLEAN_X_COUNTERFACTUALS.csv','SOURCE_WO011.md'):files[name]=OUT/name
    for p in RUN.rglob('*'):
        if p.is_file() and p.suffix in ('.json','.jsonl','.csv','.log','.png','.pdf') and 'states' not in p.parts and 'inherited_backups' not in p.parts:
            files['evidence/'+p.relative_to(RUN).as_posix()]=p
    parent=read(OUT/'PREPARATION_RELEASE.json')
    for n in parent['code']:files['parent_code/'+n]=ROOT/n
    save(RUN/'HANDOFF_MANIFEST.json',dict(files={n:sha(p) for n,p in files.items()},actor_and_replay_binaries_included=False,raw_phase_A_paths_included=False,utc=utc()))
    files['HANDOFF_MANIFEST.json']=RUN/'HANDOFF_MANIFEST.json'
    archive=RUN/'WO-011_USER_RUN_PACKAGE_20261030.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for n,p in sorted(files.items()):z.write(p,n)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('Archive failed CRC check')
    r=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),entries=len(files),crc_passed=True,utc=utc())
    if desktop:
        desk=Path('C:/Users/User/Desktop');bundle=desk/'WO-011_Preparation_20261030';bundle.mkdir(exist_ok=True)
        for n,p in files.items():
            target=bundle/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
            if sha(target)!=sha(p):raise ValueError('Desktop evidence differs')
        for p in (OUT/'WO-011_PREPARATION_REPORT_20261030.md',OUT/'WO-011_COMPLETE_RESCUE_REPORT.md',archive):
            target=desk/p.name;shutil.copy2(p,target)
            if sha(target)!=sha(p):raise ValueError('Desktop deliverable differs')
        r.update(desktop_report=str(desk/'WO-011_PREPARATION_REPORT_20261030.md'),desktop_archive=str(desk/archive.name),desktop_files_verified=len(files))
    save(RUN/'DELIVERY.json',r);print(__import__('json').dumps(r,indent=2))
