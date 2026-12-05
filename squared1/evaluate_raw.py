from .planner import *
def stage(mon):
 return 0 if not mon.approach else (1 if not mon.lift and mon.ready<3 else (2 if not mon.lift else (3 if not mon.aligned else 4)))
import argparse,time
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
e=Engine();p=Planner();m=json.loads((R/'manifest.json').read_text())
out=R/('smoke_evaluation.json' if args.smoke else 'evaluation.json');assert not out.exists();results={};hashes={};start=time.time()
assert not out.exists(),out
for method in ['pure_bc','raw']:
 rows=[]
 for scene in ([980501,980501] if args.smoke else m['test_scenes']):
  obs,ih=e.reset(scene);mon=Monitor(e,obs);targets=p.targets(obs);trace=[];counts=[0]*7;stagecounts=[0]*5;dwell=[0]*5;latency=[]
  assert scene not in hashes or hashes[scene]==ih;hashes[scene]=ih
  for t in range(400):
   z,nominal=e.observe(obs);a=nominal;s=stage(mon);dwell[s]+=1
   if method!='pure_bc' and e.step%10!=9:
    ts=time.perf_counter();h=min(5,9-e.step%10);c=p.candidates(nominal,h);f,_=e.features(z,c)
    with torch.no_grad():scores=-p.distances(f,targets,s,e.step%10+c.shape[1])
    assert np.isfinite(scores).all();ci=int(scores.argmax());a=c[ci,0];counts[ci]+=1;stagecounts[s]+=1;latency.append(time.perf_counter()-ts)
   assert np.array_equal(a[3:],nominal[3:]);trace.append(a.copy());obs,success,done=e.step_env(z,a);mon.update(obs)
   if success or done:break
  row=dict(scene=scene,success=bool(success),approach=mon.approach,lift=mon.lift,aligned=mon.aligned,initial_hash=ih,action_hash=digest(trace),steps=t+1,candidate_counts=counts,stage_counts=stagecounts,stage_dwell=dwell,scoring_ms=float(np.mean(latency)*1000) if latency else None,physics_error=None)
  if args.smoke:
   if rows:assert row['action_hash']==rows[0]['action_hash'],'Nondeterministic controller'
  rows.append(row);results[method]=rows;write(out,dict(results=results,completed=sum(map(len,results.values())),total=(4 if args.smoke else 2*len(m['test_scenes'])),elapsed_seconds=time.time()-start));print(method,scene,success,len(rows),flush=True)
if args.smoke:write(R/'evaluation_validation.json',dict(passed=True,both_arms_duplicate=True,paired_initial_states=True))
