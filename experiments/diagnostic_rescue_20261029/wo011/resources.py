import time
from .common import *
from experiments.diagnostic_rescue_20261029.training import resource_sample as inherited_sample

def pressure(r):
    return (r.get('memory_percent',100)>=88.0 or r['host_available']<=1_800_000_000 or
        r.get('gpu_temperature') is None or r['gpu_temperature']>=80 or r.get('gpu_free_MiB',0)<1536 or r['disk_free']<5*1024**3)

class Resources:
    def __init__(self,path):self.path=path;self.last=0.;self.reading=None
    def sample(self,force=False):
        if force or self.reading is None or time.time()-self.last>=10:
            import psutil
            r=inherited_sample();r['memory_percent']=psutil.virtual_memory().percent
            self.reading=r;self.last=time.time();note(self.path,r)
        return self.reading
    def tick(self,persist,deadline):
        r=self.sample()
        if pressure(r):
            persist();note(self.path.with_name('resource_pauses.jsonl'),dict(status='PAUSED',utc=utc(),reading=r))
            while pressure(r):
                check(deadline);time.sleep(.5);r=self.sample()
            note(self.path.with_name('resource_pauses.jsonl'),dict(status='RESUMED',utc=utc(),reading=r))

def backend_for(design,seed):
    if seed in (11,23,47):
        if design=='D4_CORE':return 'cpu'
        if design=='D3' and seed==47:return 'cuda:0'
        return 'cpu'
    return 'cuda:0' if seed in (59,83) else 'cpu'
