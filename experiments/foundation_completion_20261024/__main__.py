import sys,os,argparse
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE';sys.path.append(r'C:/Users/User/AppData/Roaming/Python/Python312/site-packages')
p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','tests','learn','diagnose','regime','conventional','coverage','verify','checkpoint-check','acquire','finalize','campaign']);a=p.parse_args()
if a.command=='prepare':
 from .common import prepare
 prepare()
elif a.command=='campaign':
 raise RuntimeError('I1 and single-test K are accepted; H, final source/endpoints/gamma/teacher/budget/protocol and scientific freeze remain unresolved. No campaign authorized.')
else:
 import importlib
 importlib.import_module('.'+{'tests':'tests','learn':'learning_check','diagnose':'regime_diagnosis','regime':'regime_runs','conventional':'conventional','coverage':'coverage','verify':'verification','checkpoint-check':'checkpoint_readback','acquire':'source_acquisition','finalize':'finalize'}[a.command],__package__).run()
