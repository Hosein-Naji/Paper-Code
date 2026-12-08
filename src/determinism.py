"""Extracted from Final_Project_Code.ipynb (REVISION_PLAN.md Phase 6). Do not edit by hand;
edit the notebook or re-run scripts. Behavior-identical to the verified pipeline."""
# --- Reproducibility & determinism setup (revision Phase 0) ---
import os, random
import numpy as np

GLOBAL_SEED = 42

def set_global_determinism(seed: int = GLOBAL_SEED):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    except ImportError:
        pass


# Record library versions alongside artifacts for reproducibility
import sys, platform, json
def record_versions(path='outputs/run_environment.json'):
    info = {'python': sys.version.split()[0], 'platform': platform.platform(),
            'seed': GLOBAL_SEED, 'numpy': np.__version__}
    for mod in ('pandas', 'sklearn', 'scipy', 'torch', 'matplotlib'):
        try:
            info[mod] = getattr(__import__(mod), '__version__', '?')
        except Exception:
            info[mod] = None
    os.makedirs('outputs', exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(info, f, indent=2)
    os.replace(tmp, path)
    return info
