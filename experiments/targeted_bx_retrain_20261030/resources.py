import time
import psutil
from .common import *
from experiments.diagnostic_rescue_20261029.training import resource_sample
from experiments.diagnostic_rescue_20261029.wo011.resources import pressure

class Resources:
    def __init__(self,path): self.path=path; self.last=0.; self.reading=None
    def sample(self,force=False):
        if force or self.reading is None or time.time()-self.last>=10:
            r=resource_sample(); r['memory_percent']=psutil.virtual_memory().percent
            self.reading=r; self.last=time.time(); append(self.path,r)
        return self.reading
    def tick(self,persist,chunk=False):
        r=self.sample()
        if pressure(r):
            persist(); append(self.path.with_name('resource_pauses.jsonl'),dict(utc=utc(),status='PAUSED',reading=r))
            while pressure(r): check(); time.sleep(.5); r=self.sample()
            append(self.path.with_name('resource_pauses.jsonl'),dict(utc=utc(),status='RESUMED',reading=r))
