"""WO-008. Importing this package never dispatches training or evaluation."""
import os
import sys
from pathlib import Path

# Append, rather than prepend: an obsolete third-party asyncio package exists
# in this user site and must not shadow Python 3.12's standard library.
site = str(Path('C:/Users/User/AppData/Roaming/Python/Python312/site-packages'))
if site not in sys.path:
    sys.path.append(site)
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
