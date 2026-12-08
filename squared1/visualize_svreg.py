"""Capture the actual raw all-stage planner scores; never reconstruct scores afterward."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,base64,hashlib,json
from pathlib import Path


def record(run,output,scene,verify=True):
    os.environ['SQUARED1_RUN']=str(Path(run).resolve())
    from .planner import Engine,Planner,Monitor,KEY,np,torch,digest
    import robomimic.utils.file_utils as F
    import imageio.v2 as imageio
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    e=Engine();p=Planner()
    e.env,_=F.env_from_checkpoint(ckpt_path=e.checkpoint,render_offscreen=True)
    manifest=json.loads((Path(run)/'manifest.json').read_text())
    captured={}
    original_candidates=p.candidates;original_distances=p.distances
    def candidates(a,h):
        result=original_candidates(a,h);captured['candidates']=result.copy();return result
    def distances(z,targets,s,phase):
        result=original_distances(z,targets,s,phase);captured['distances']=result.copy();return result
    p.candidates=candidates;p.distances=distances
    def stage(m):return 0 if not m.approach else (1 if not m.lift and m.ready<3 else (2 if not m.lift else (3 if not m.aligned else 4)))
    obs,ih=e.reset(scene);mon=Monitor(e,obs);targets=p.targets(obs)
    frames=[];actions=[];success=False
    writer=imageio.get_writer(str(out/'rollout.mp4'),fps=20)
    try:
        for t in range(400):
            z,nominal=e.observe(obs);s=stage(mon);captured.clear()
            phase=e.step%10;h=min(5,9-phase)
            # The production choose method computes scores once and executes the selected first action.
            action,ci=p.choose(e,z,nominal,targets,s)
            assert np.array_equal(action[3:],nominal[3:])
            g=np.asarray(obs[KEY]).reshape(16,14)
            writer.append_data(e.env.env.sim.render(480,360,camera_name='agentview')[::-1].copy())
            frames.append(dict(step=t,stage=s,phase=phase,horizon=h,fallback=h==0,selected=ci,
                nominal=nominal.tolist(),action=action.tolist(),positions=g[[12,14,15],:3].tolist(),
                candidates=captured['candidates'][:,0].tolist() if h else [],
                distances=captured['distances'].tolist() if h else [],terminal=False))
            actions.append(action.copy());obs,success,done=e.step_env(z,action);mon.update(obs)
            if success or done:break
        writer.append_data(e.env.env.sim.render(480,360,camera_name='agentview')[::-1].copy())
        g=np.asarray(obs[KEY]).reshape(16,14)
        frames.append(dict(frames[-1],step=len(actions),terminal=True,positions=g[[12,14,15],:3].tolist()))
    finally:
        writer.close();p.candidates=original_candidates;p.distances=original_distances
    report=dict(scene=scene,training_seed=manifest['policy_seed'],success=bool(success),steps=len(actions),
        initial_hash=ih,action_hash=digest(actions),native_action_parity=None,fps=20,
        checkpoint_hashes={k:manifest[k]['checkpoint_sha256'] for k in ('pure','svreg')},
        targets_sha256=hashlib.sha256((Path(run)/'targets.npz').read_bytes()).hexdigest(),
        score_definition='Minimum over 8 retrieved demo targets of mean squared normalized latent difference; lower is preferred',
        physics_error=None,frames=frames)
    if verify:
        obs,ih2=e.reset(scene);m=Monitor(e,obs);targets2=p.targets(obs);native=[]
        for t in range(400):
            # Exact evaluate_raw scoring path, without hooks/rendering/diagnostics.
            z,nominal=e.observe(obs);a=nominal;s=stage(m)
            if e.step%10!=9:
                h=min(5,9-e.step%10);c=p.candidates(nominal,h);f,_=e.features(z,c)
                with torch.no_grad():scores=-p.distances(f,targets2,s,e.step%10+c.shape[1])
                a=c[int(scores.argmax()),0]
            native.append(a.copy());obs,ok,done=e.step_env(z,a);m.update(obs)
            if ok or done:break
        assert ih2==ih and np.array_equal(np.asarray(native),np.asarray(actions))
        assert bool(ok)==bool(success)
        report['native_action_parity']=True
    (out/'trace.json').write_text(json.dumps(report,separators=(',',':')))
    template=Path(__file__).with_name('svreg_playback.html').read_text()
    template=template.replace('__TRACE_DATA__',json.dumps(report,separators=(',',':')).replace('</','<\\/'))
    template=template.replace('__VIDEO_DATA__',base64.b64encode((out/'rollout.mp4').read_bytes()).decode())
    (out/'playback.html').write_text(template)
    print(json.dumps({k:v for k,v in report.items() if k!='frames'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',help='Planner directory with manifest.json and matching targets.npz')
    p.add_argument('output');p.add_argument('--scene',type=int,default=1340000)
    a=p.parse_args();record(a.run,a.output,a.scene)
