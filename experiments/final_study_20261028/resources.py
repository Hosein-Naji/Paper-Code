import shutil
import subprocess
import time
import psutil
import torch
from .common import *

class Resources:
    def __init__(self,dest,*,chunk_pause=.05,engineering=False):
        self.dest=dest;self.chunk_pause=chunk_pause;self.last=-1e9;self.cooling_seconds=0.;self.cached=None;self.engineering=engineering
    def sample(self):
        r=dict(utc=utc(),host_available=psutil.virtual_memory().available,disk_free=shutil.disk_usage(OUT).free,
               gpu_allocated=torch.cuda.memory_allocated(0),gpu_reserved=torch.cuda.memory_reserved(0))
        try:
            proc=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,memory.free,utilization.gpu,power.draw',
                                 '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4,creationflags=0x08000000)
            vals=proc.stdout.strip().splitlines()[0].split(',')
            r.update(temperature=float(vals[0]),gpu_free=float(vals[1])*1048576,utilization=float(vals[2]),watts=float(vals[3]),telemetry='AVAILABLE')
        except Exception as e:r.update(telemetry='UNAVAILABLE',error=repr(e))
        append(self.dest/'telemetry.jsonl',r);self.cached=r;self.last=time.perf_counter();return r
    @staticmethod
    def pressure(r,cooling=False):
        hot=r.get('temperature',100)>72 if cooling else r.get('temperature',100)>=82
        return (r['telemetry']!='AVAILABLE' or hot or
                r.get('gpu_free',0)<1.5*1024**3 or r['gpu_allocated']>4*1024**3 or r['host_available']<1.5*1024**3 or r['disk_free']<5*1024**3)
    def tick(self,checkpoint,chunk=False):
        if time.perf_counter()-self.last>=10:
            r=self.sample()
            if self.pressure(r):
                checkpoint();start=time.perf_counter();save(self.dest/'RESOURCE_PAUSE.json',dict(status='PAUSED',reason=r))
                try:
                    while True:
                        check_stop();time.sleep(1)
                        if time.perf_counter()-self.last<10:continue
                        r=self.sample()
                        if not self.pressure(r,cooling=True):break
                finally:self.cooling_seconds+=time.perf_counter()-start
                save(self.dest/'RESOURCE_PAUSE.json',dict(status='RESUMED',seconds=self.cooling_seconds,telemetry=r))
        if chunk:
            pause=max(self.chunk_pause,.5 if self.cached and self.cached.get('temperature',0)>78 else 0)
            if pause:time.sleep(pause);self.cooling_seconds+=pause
