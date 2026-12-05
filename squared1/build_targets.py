import h5py,time
from .engine import *
from .target_rules import geometry,predicates
assert not (R/'targets.npz').exists()
e=ScorerEngine();m=json.loads((R/'manifest.json').read_text());goals=[];xy=[];records=[];calibration=[]
@torch.no_grad()
def encode_window(graph,t,phase):
 # A milestone can be represented at each recurrent phase using phase+1 causal observations.
 start=t-phase;idx=np.maximum(np.arange(start,t+1),0)
 x=torch.tensor(graph[idx],device='cuda',dtype=torch.float32)[None]
 capture=[];h=e.actor.core.readout.register_forward_hook(lambda mod,ins,out:capture.append(out))
 try:e.actor.forward_train({KEY:x})
 finally:h.remove()
 return capture[0][0,-1].cpu().numpy()
with h5py.File(m['graph_dataset'],'r') as f:
 for num,name in enumerate(m['target_demos']):
  d=f['data'][name];g=d['obs'][KEY][:];z0=float(geometry(g[0])[1][2]);times=[];after=0
  for stage in range(4):
   found=None
   for t in range(after,len(g)-2):
    if all(predicates(g[u],z0)[stage] for u in range(t,t+3)):found=t+2;break
   if found is None:break
   times.append(found);after=found
  valid=len(times)==4 and bool(np.max(d['rewards'][:])>0)
  if valid:
   times.append(len(g)-1)
   goals.append([[encode_window(g,t,p) for p in range(10)] for t in times]);xy.append(geometry(g[0])[1][:2])
   calibration.extend(encode_window(g,t,t%10) for t in range(0,len(g),10))
  records.append(dict(demo=name,valid=valid,milestones=times,frames=len(g)))
  write(R/'target_progress.json',dict(completed=num+1,total=len(m['target_demos']),accepted=len(goals)))
  print(name,valid,times,flush=True)
assert len(goals)>=20,'Insufficient complete subgoal coverage; stop rather than improvise thresholds'
scale=np.maximum(np.std(calibration,axis=0),.1).astype(np.float32)
np.savez_compressed(R/'targets.npz',goals=np.asarray(goals),initial_xy=np.asarray(xy),scale=scale)
write(R/'target_report.json',dict(accepted=len(goals),attempted=len(records),records=records,scale_floor=.1,goal_shape=list(np.asarray(goals).shape)))
