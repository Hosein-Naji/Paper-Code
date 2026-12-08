"""Read-only counters and pointer verification. No learners or policies."""
import psutil
from .common import *
from .registry import jobs,policy_cases

def status():
    root=OUT/'phase1';training=0;completed=0;cycles=0;paths=0;partial=[]
    for j in jobs(1):
        d=root/'jobs'/j['job_id'];p=d/'LATEST.json'
        if (d/'TRAINING_MANIFEST.json').exists():training+=1;cycles+=read(d/'TRAINING_COMPLETE.json')['cycles']
        elif p.exists():
            point=read(p);cycles+=point['cycles'];partial.append(dict(job=j['job_id'],**{k:point[k] for k in ('transitions','cycles','optimizer_steps')}))
        if (d/'COMPLETE.json').exists():completed+=1
        paths+=sum((d/'evaluation'/c['case_id']/'COMPLETE.json').exists() for c in policy_cases(j))
    for directory in ('benchmarks','published'):paths+=len(list((root/directory).glob('*/COMPLETE.json')))
    diagnostics=[]
    if (OUT/'DIAGNOSTICS_REGISTRY.json').exists():
        for j in read(OUT/'DIAGNOSTICS_REGISTRY.json'):
            d=OUT/'diagnostics/paths'/j['diagnostic_id'];diagnostics.append(dict(id=j['diagnostic_id'],status='COMPLETE' if (d/'COMPLETE.json').exists() else 'PARTIAL' if (d/'PROGRESS.json').exists() else 'NOT_RUN'))
    queue=read(OUT/'sequence/STATUS.json') if (OUT/'sequence/STATUS.json').exists() else dict(status='PREPARED_AWAITING_USER_DIAGNOSTICS')
    appendix=read(OUT/'phase2/STATUS.json') if (OUT/'phase2/STATUS.json').exists() else dict(status='DEFERRED_NOT_RUN',retained_PPO_complete=8,retained_TD3_partial=True)
    lock=OUT/'sequence/QUEUE.lock';live=False
    if lock.exists():
        p=read(lock)
        try:live=psutil.Process(p['pid']).create_time()==p['created']
        except psutil.Error:pass
    return dict(queue=queue,live_queue=live,training_complete=training,complete_SAC_jobs=completed,planned_SAC_jobs=60,
        logical_cycles_committed=cycles,logical_cycles_remaining=3000000-cycles,paths_complete=paths,paths_required=296,partial_jobs=partial,
        diagnostics_complete=sum(j['status']=='COMPLETE' for j in diagnostics),diagnostics=diagnostics,appendix=appendix,
        report=read(root/'REPORT_STATUS.json') if (root/'REPORT_STATUS.json').exists() else dict(status='NOT_GENERATED'),
        actor_constructions=0,policy_calls=0)

def verify_stop():
    s=status()
    if s['live_queue']:raise RuntimeError('Still running: wait for the terminal prompt')
    terminal=s['queue']['status']
    if terminal not in ('INTERRUPTED','DIAGNOSTICS_COMPLETE','CORE_COMPLETE_APPENDIX_PENDING','PREPARED_AWAITING_USER_DIAGNOSTICS'):
        raise RuntimeError('Clean sequence stop not established: '+terminal+'; inspect failure/status first')
    count=0
    for folder in (OUT/'phase1',OUT/'diagnostics',OUT/'phase2'):
        for name,subfolder in [('LATEST.json','states'),('PROGRESS.json','progress_states')]:
            for pointer in folder.rglob(name):
                p=read(pointer);file=(pointer.parent/p['path']).resolve()
                if not file.is_relative_to((pointer.parent/subfolder).resolve()) or sha(file)!=p['sha256']:raise ValueError('Committed recovery file damaged: '+str(pointer))
                count+=1
    return dict(clean_stop=True,pointers_verified=count,live_queue=False,status=terminal,
        shutdown='Normal shutdown after returned terminal prompt; forced termination can lose work since last commit')
