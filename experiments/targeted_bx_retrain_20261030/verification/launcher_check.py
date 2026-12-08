"""No-training orchestration fixture. Historical functions are mocked, never run."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
sys.path.append('C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
import torch
from experiments.targeted_bx_retrain_20261030 import campaign as c,common as m,reporting as r
from experiments.final_study_20261028 import appendix as a,common as original

def run():
    recorded=[];start_stop=original.STOP
    base=m.OUT/'qualification/launcher_fixture';base.mkdir(exist_ok=True)
    root=base/__import__('uuid').uuid4().hex;old=root/'original';out=root/'new'
    old.mkdir(parents=True);out.mkdir()
    m.save(out/'PREPARATION_ACCOUNTING.json',dict(charged_seconds=1500.))
    m.save(out/'DESIGN.json',dict(qualification_sha256='fixture'))
    stop_once=[True]
    def appendix(**kw):
        recorded.append('appendix')
        (old/'phase2').mkdir(exist_ok=True)
        original.STOP=stop_once[0]
        m.save(old/'phase2/STATUS.json',dict(status='INTERRUPTED' if stop_once[0] else 'FULL_STUDY_COMPLETE'))
    def handoff():
        assert m.read(old/'phase2/STATUS.json')['status']=='FULL_STUDY_COMPLETE'
        recorded.append('handoff-published')
        (out/'appendix_handoff').mkdir(exist_ok=True)
        m.save(out/'appendix_handoff/COMPLETE.json',dict(fixture=True))
    def barrier():
        assert (out/'appendix_handoff/COMPLETE.json').exists()
        recorded.append('barrier-verified')
    def status():
        complete=(out/'appendix_handoff/COMPLETE.json').exists()
        return dict(appendix_handoff_complete=complete,appendix_complete=40 if complete else 0,appendix_paths=40 if complete else 0)
    def pool(deadline):
        assert 'handoff-published' in recorded and recorded[-1]=='barrier-verified'
        recorded.append('pool-called-no-worker')
    def target():
        recorded.append('report-called-no-actor')
        return dict(status='COMPLETE_EXPLORATORY')
    with ExitStack() as stack:
        for module,name,value in [(c,'OUT',out),(c,'OLD',old),(m,'OUT',out),(c,'verify',lambda:None),
            (c,'verify_stop',lambda:dict(clean_stop=True)),(c,'live',lambda p:False),(c,'status',status),
            (c,'pool',pool),(c,'partial_note',lambda x:None),(c,'sha',lambda p:'fixture'),
            (a,'run',appendix),(r,'appendix_handoff',handoff),(r,'verify_appendix_barrier',barrier),
            (r,'targeted_handoff',target),(r,'writing_note',lambda:None)]:
            stack.enter_context(patch.object(module,name,value))
        c.run()
        assert recorded==['appendix']
        assert m.read(out/'STATUS.json')['status']=='PAUSED'
        assert not (out/'BUDGET.json').exists()
        stop_once[0]=False;recorded.clear();c.run(resume=True)
        assert recorded==['appendix','handoff-published','barrier-verified','pool-called-no-worker','report-called-no-actor']
        budget=m.read(out/'BUDGET.json');assert budget['preparation_seconds_charged']==1500.
        assert m.read(out/'STATUS.json')['status']=='COMPLETE_EXPLORATORY'
        recorded.clear();c.run(resume=True)
        assert recorded==['barrier-verified'] and m.read(out/'BUDGET.json')==budget
    original.STOP=start_stop;m.STOP=False;m.DEADLINE=None
    result=dict(passed=True,fixture_root=str(root),substantive_jobs_launched=0,actors_constructed=0,
        checks=['Interrupted appendix cannot start StageB or its clock',
                'Resume preserves order:original appendix,published handoff,verified barrier,pool,report',
                'StageB subtracts preparation charge from single persisted3h budget',
                'Repeated completed launcher performs verification only;no duplicate queue or clock reset'])
    m.save(m.OUT/'qualification/LAUNCHER_CONTROL_CHECK.json',result)
    print(result)

if __name__=='__main__':run()
