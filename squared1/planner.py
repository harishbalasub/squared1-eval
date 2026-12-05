from .engine import *
def geom(obs):
 g=np.asarray(obs[KEY]).reshape(16,14);return g[12,:3],g[14,:3]
class Monitor:
 def __init__(self,e,obs):
  self.e=e;self.z0=float(geom(obs)[1][2]);self.ap=0;self.ready=0;self.clear=0;self.approach=False;self.lift=False;self.aligned=False;self.align_count=0
  self.nut=next(n for n in e.env.env.nuts if 'square' in n.name.lower())
 def update(self,obs):
  ee,n=geom(obs);grasp=bool(self.e.env.env._check_grasp(self.e.env.env.robots[0].gripper,self.nut.contact_geoms));height=float(n[2]-self.z0)
  self.ap=self.ap+1 if np.linalg.norm(ee-n)<.08 else 0
  self.approach|=self.ap>=3
  self.ready=self.ready+1 if grasp else 0
  self.clear=self.clear+1 if grasp and height>.04 else 0
  self.lift|=self.clear>=5
  g=np.asarray(obs[KEY]).reshape(16,14);self.align_count=self.align_count+1 if self.lift and height>.03 and np.linalg.norm(n[:2]-g[15,:2])<.03 else 0
  self.aligned|=self.align_count>=3
  return grasp,height
class Planner:
 def __init__(self):
  d=np.load(R/'targets.npz');self.goals=d['goals'];self.xy=d['initial_xy'];self.scale=d['scale'];self.weights=np.ones((5,128),np.float32)
 def targets(self,obs):return self.goals[np.argsort(((self.xy-geom(obs)[1][:2])**2).sum(1))[:8]]
 def candidates(self,a,h):
  c=np.tile(a,(7,h,1)).astype(np.float32)
  for axis in range(3):c[1+2*axis,:,axis]+=.08;c[2+2*axis,:,axis]-=.08
  c[:,:,:3]=np.clip(c[:,:,:3],-1,1)
  c[:,:,3:]=a[3:]
  return c
 def distances(self,z,targets,s,phase):
  return ((((z[:,None]-targets[:,s,phase][None])/self.scale)**2)*self.weights[s]).mean(-1).min(-1)
 def choose(self,e,z,a,targets,s):
  h=min(5,9-e.step%10)
  if not h:return a,0
  c=self.candidates(a,h);future,_=e.features(z,c);d=self.distances(future,targets,s,e.step%10+h);assert np.isfinite(d).all();idx=int(d.argmin())
  assert np.array_equal(c[idx,0,3:],a[3:]);return c[idx,0],idx
