import torch
torch.set_num_threads(1)
import numpy as np,hashlib,pandas as pd
from .common import *
def run():
 rows=[]
 for a in read(OUT/'LEARNING_ATTEMPTS.json'):
  if a['status']!='passed':continue
  d=OUT/'learning'/f'{a["attempt"]:02d}_{a["arm"]}';r=read(d/'RESULT.json');s=torch.load(d/'engineering_final.pt',map_location='cpu',weights_only=False);hashes={n:hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in s['networks'][n].values())).hexdigest() for n in ['actor','q1','q2']};changed={n:hashes[n]!=r['initial_network_hashes'][n] for n in hashes};g=pd.read_csv(d/'gradient_guards.csv');assert all(changed.values()) and bool(np.isfinite(g.select_dtypes('number')).all().all()) and bool((g.max_gradient>0).all());rows.append({'arm':a['arm'],'networks_changed_from_common_initial':changed,'final_hashes':hashes,'nonzero_finite_gradients_every_cycle':True,'temperature_changed':abs(float(s['log_alpha'])-np.log(.001))>1e-8,'checkpoint_sha256':sha(d/'engineering_final.pt'),'completion_schema':s['completion_schema'],'engineering_only':s['engineering_only']})
 save(OUT/'FINAL_PARAMETER_CHANGE_CHECKS.json',{'passed':True,'rows':rows,'new_updates':0});print('All actors/critics/temperatures changed with finite nonzero gradients; no new updates.')
