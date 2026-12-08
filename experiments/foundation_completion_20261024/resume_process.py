import sys,time
import torch
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
from .learning_check import CompletionSAC,environment,advance,compare_tree
from .common import *
from experiments.foundation_revision_20261024.contracts import LearningConfig
def run():
 dest=pathlib.Path(sys.argv[1]);loaded=torch.load(dest/'checkpoint_update200.pt',map_location='cpu',weights_only=False);expected=torch.load(dest/'expected_resume.pt',map_location='cpu',weights_only=False);agent=CompletionSAC(11,LearningConfig(),2048,'cpu');env=environment('B');obs=agent.restore(loaded,env,loaded['identity'],allow_engineering=True);seconds=0
 for j in range(10):
  obs,rec,_=advance(agent,env,obs);t0=time.perf_counter();loss=agent.update();seconds+=time.perf_counter()-t0;compare_tree(rec,expected['branch'][j]['transition']);compare_tree(agent.replay.last_indices,expected['branch'][j]['indices']);compare_tree(loss,expected['branch'][j]['loss'])
 compare_tree(agent.checkpoint(env,obs,loaded['identity']),expected['end']);save(dest/'fresh_process_gradient_guards.json',agent.guard_observations);save(dest/'FRESH_PROCESS_RESUME.json',{'passed':True,'new_process':True,'cycles':10,'update_seconds':seconds,'all_states_losses_actions_batches_exact':True,'physical_updates':10,'final_logical_update':210});print('Fresh-process10-cycle continuation exactly matches uninterrupted state and losses.')
if __name__=='__main__':run()
