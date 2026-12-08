import os,sys,pathlib,json
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
sys.path.append(r'C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
import pandas as pd
from .regime import fit_diagnostic
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);m=json.loads((out/'WO004_MANIFEST.json').read_text());job=next(j for j in m['jobs'] if j['job_id']==sys.argv[3]);d=out/'data'/job['contract'];mask=pd.read_csv(d/f"masks_{job['fold']}.csv");x=pd.read_parquet(d/'weekly_X.parquet');b=pd.read_parquet(d/'weekly_B.parquet');cal=pd.read_parquet(d/'weekly_calendar.parquet');result=fit_diagnostic(x,b,cal,mask,job,out/'hmm'/job['job_id']);print(json.dumps({k:result[k] for k in ['job_id','iterations','converged','spearman','rv21_reference']}))
