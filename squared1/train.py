"""Train one of the three required components; never resume or overwrite implicitly."""
import argparse,json,random,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--model',choices=['bc_rnn','temporal_bc','svreg'],required=True);p.add_argument('--seed',type=int,choices=range(101,111),required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--max-grad-norm',type=float,default=None,help='Temporal BC / SVReg: optional global gradient L2 cap (e.g. 10); disabled by default');a=p.parse_args()
if a.max_grad_norm is not None:
 if a.model not in ('temporal_bc','svreg'):p.error('--max-grad-norm is supported only for temporal_bc and svreg')
 if not math.isfinite(a.max_grad_norm) or a.max_grad_norm<=0:p.error('--max-grad-norm must be finite and positive')
if a.model=='temporal_bc':from .models import temporal_bc
elif a.model=='svreg':from .models import temporal_svreg
from . import selection
import mimicgen
from robomimic.config import config_factory
from robomimic.scripts.train import train
from robomimic.utils.torch_utils import get_torch_device
c=json.loads((Path(__file__).resolve().parents[1]/'configs'/f'{a.model}.json').read_text())
if a.max_grad_norm is not None:c['algo']['max_grad_norm']=a.max_grad_norm
assert a.dataset.is_file(),a.dataset
c['train'].update(data=str(a.dataset.resolve()),output_dir=str(a.output.resolve()),seed=a.seed)
c['experiment']['name']=f'{a.model}_seed{a.seed}'
if a.max_grad_norm is not None:c['experiment']['name']+=f'_clip{a.max_grad_norm:g}'
if a.smoke:
 c['experiment']['name']+='_smoke';c['experiment']['epoch_every_n_steps']=2;c['experiment']['rollout'].update(n=1,horizon=5,rate=1);c['experiment']['save']['every_n_epochs']=1;c['train'].update(num_epochs=1,batch_size=2,hdf5_cache_mode='low_dim')
out=a.output/c['experiment']['name']
if out.exists():raise FileExistsError(out)
a.output.mkdir(parents=True,exist_ok=True)
(a.output/(c['experiment']['name']+'_config.json')).write_text(json.dumps(c,indent=2))
config=config_factory(c['algo_name'])
with config.values_unlocked():config.update(c)
config.lock();random.seed(a.seed)
train(config,get_torch_device(try_to_use_cuda=True))
