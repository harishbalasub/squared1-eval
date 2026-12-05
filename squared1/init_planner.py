import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--pure',type=Path,required=True);p.add_argument('--svreg',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--seed',type=int,choices=range(101,106),required=True);p.add_argument('--seed-start',type=int,default=1340000);p.add_argument('--episodes',type=int,default=100);a=p.parse_args()
if a.run.exists():raise FileExistsError(a.run)
assert a.dataset.is_file()
def ckpt(p):
 assert p.is_file();return dict(checkpoint=str(p.resolve()),checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
m=dict(pure=ckpt(a.pure),svreg=ckpt(a.svreg),policy_seed=a.seed,graph_dataset=str(a.dataset.resolve()),test_scenes=list(range(a.seed_start,a.seed_start+a.episodes)),horizon=400,target_demos=json.loads((Path(__file__).resolve().parents[1]/'configs/target_demos.json').read_text()))
a.run.mkdir(parents=True);(a.run/'manifest.json').write_text(json.dumps(m,indent=2))
