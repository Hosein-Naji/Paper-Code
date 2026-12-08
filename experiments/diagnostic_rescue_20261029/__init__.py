"""WO-010 isolated exploratory diagnostics; imports never dispatch work."""
import os
import sys
from pathlib import Path
sys.dont_write_bytecode = True
site = 'C:/Users/User/AppData/Roaming/Python/Python312/site-packages'
if site not in sys.path:
    sys.path.append(site)
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
