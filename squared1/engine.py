"""Frozen temporal-SVReg policy, common candidate generator and causal predictor context."""
import os,sys,json,random,hashlib,copy
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
R=Path(os.environ['SQUARED1_RUN']).resolve()
from .models import temporal_svreg
import mimicgen
import numpy as np,torch
import robomimic.utils.file_utils as F
from .models.graph import KEY

def digest(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
class ScorerEngine:
 def __init__(self):
  torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
  self.manifest=json.loads((R/'manifest.json').read_text());self.manifest=self.manifest['svreg'];self.checkpoint=self.manifest['checkpoint']
  assert hashlib.sha256(Path(self.checkpoint).read_bytes()).hexdigest()==self.manifest['checkpoint_sha256']
  policy,_=F.policy_from_checkpoint(ckpt_path=self.checkpoint,device=torch.device('cuda'));self.policy=policy;self.actor=policy.policy.nets['policy'];self.actor.eval();self.actor.requires_grad_(False)
  self.env,_=F.env_from_checkpoint(ckpt_path=self.checkpoint);self.aux=getattr(self.actor,"jepa_aux",None)
  assert self.aux is None or self.aux.variant=='svreg';assert self.env.env.control_freq==20
 def reset(self,seed):
  random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);obs=self.env.reset();torch.manual_seed(seed+1000000)
  self.memory=None;self.predictor_memory=None;self.step=0
  return obs,digest(self.env.get_state()['states'])
 @torch.no_grad()
 def observe(self,obs):
  if self.step%10==0:self.memory=None;self.predictor_memory=None
  x=torch.as_tensor(obs[KEY],device='cuda',dtype=torch.float32).reshape(1,1,-1)
  # Hook captures the exact shared post-memory readout from the same forward pass.
  capture=[];handle=self.actor.core.readout.register_forward_hook(lambda m,i,o:capture.append(o))
  try:dist,self.memory=self.actor.forward_train({KEY:x},rnn_init_state=self.memory,return_state=True)
  finally:handle.remove()
  z=capture[0][:,0];nominal=dist.sample()[0,0].cpu().numpy()
  assert np.isfinite(nominal).all();return z,nominal
 @torch.no_grad()
 def advance(self,z,action):
  if self.aux is None:self.step+=1;return
  a=torch.as_tensor(action,device='cuda',dtype=torch.float32).reshape(1,7)
  _,self.predictor_memory=self.aux.predictor(torch.cat([z,a],-1)[:,None],self.predictor_memory)
  self.step+=1
 @torch.no_grad()
 def features(self,z,actions):
  n=len(actions);zhat=z.expand(n,-1).clone();state=None if self.predictor_memory is None else self.predictor_memory.expand(-1,n,-1).contiguous().clone()
  for t in range(actions.shape[1]):
   a=torch.as_tensor(actions[:,t],device='cuda')
   h,state=self.aux.predictor(torch.cat([zhat,a],-1)[:,None],state)
   zhat=self.aux.output(h[:,0])
  return zhat.cpu().numpy(),z.expand(n,-1).cpu().numpy().copy()
 def boundary(self,obs):
  return dict(state=digest(self.env.get_state()['states']),observation=digest(obs[KEY]),memory=digest(self.memory.cpu().numpy()),predictor_memory=None if self.predictor_memory is None else digest(self.predictor_memory.cpu().numpy()),step=self.step)
 def step_env(self,z,action):
  self.advance(z,action);obs,_,done,_=self.env.step(action)
  return obs,bool(self.env.is_success()['task']),bool(done)

class Engine(ScorerEngine):
 def __init__(self):
  super().__init__()
  from .models import temporal_bc
  cfg=json.loads((R/'manifest.json').read_text())['pure']
  assert hashlib.sha256(Path(cfg['checkpoint']).read_bytes()).hexdigest()==cfg['checkpoint_sha256']
  self.pure_policy,_=F.policy_from_checkpoint(ckpt_path=cfg['checkpoint'],device=torch.device('cuda'))
  self.pure_actor=self.pure_policy.policy.nets['policy'];self.pure_actor.eval();self.pure_actor.requires_grad_(False)
  assert not hasattr(self.pure_actor,'jepa_aux')
  self.policy=self.pure_policy
 def reset(self,seed):
  obs,initial=super().reset(seed);self.pure_memory=None;return obs,initial
 @torch.no_grad()
 def observe(self,obs):
  # Scorer features/context must not consume the pure policy's action-sampling stream.
  with torch.random.fork_rng(devices=[torch.cuda.current_device()]):z,_=super().observe(obs)
  if self.step%10==0:self.pure_memory=None
  x=torch.as_tensor(obs[KEY],device='cuda',dtype=torch.float32).reshape(1,1,-1)
  dist,self.pure_memory=self.pure_actor.forward_train({KEY:x},rnn_init_state=self.pure_memory,return_state=True)
  nominal=dist.sample()[0,0].cpu().numpy();return z,nominal
