"""Record actual Temporal BC messages and GRU states without an extra forward pass."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import base64
import hashlib
import json
from pathlib import Path
import random
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


class Trace:
    """Read-only hooks; never sample, run a second forward, or change output."""
    def __init__(self, actor):
        self.handles = []
        self.messages = [None] * len(actor.core.messages)
        self.hidden = self.change = None
        self.reset = False
        for i, layer in enumerate(actor.core.messages):
            def hook(module, args, output, i=i):
                self.messages[i] = output.detach().cpu().numpy()[0].copy()
            self.handles.append(layer.register_forward_hook(hook))
        def memory(module, args, output):
            previous = args[1] if len(args) > 1 else None
            current = output[1].detach().cpu().numpy()[0].copy()
            self.reset = previous is None or bool((previous == 0).all().item())
            before = np.zeros_like(current) if previous is None else previous.detach().cpu().numpy()[0]
            self.hidden = current
            self.change = np.linalg.norm(current-before, axis=-1)
        self.handles.append(actor.temporal.register_forward_hook(memory))

    def close(self):
        for h in self.handles: h.remove()


def record(checkpoint, output, scene=950000, verify=False):
    import torch
    import imageio.v2 as imageio
    import mimicgen
    from .models import temporal_bc  # registers actual trained architecture and graph adapter
    from .models.graph import extract_graph
    import robomimic.utils.file_utils as F
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available(): raise RuntimeError('A CUDA GPU and EGL runtime are required.')
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    cfg = json.loads(ckpt['config'])
    if not cfg['algo'].get('node_temporal') or 'jepa' in cfg['algo']:
        raise ValueError('Use the pure Temporal GNN BC checkpoint, not SVReg or BC-RNN.')
    policy, _ = F.policy_from_checkpoint(ckpt_dict=ckpt, device=torch.device('cuda'))
    env, _ = F.env_from_checkpoint(ckpt_dict=ckpt, render_offscreen=True)
    if env.name != 'Square_D1': raise ValueError(f'Expected Square_D1, got {env.name}')
    actor = policy.policy.nets['policy']
    horizon = cfg['experiment']['rollout']['horizon']
    def reset():
        random.seed(scene); np.random.seed(scene); torch.manual_seed(scene)
        policy.start_episode(); obs = env.reset()
        initial_hash = hashlib.sha256(np.asarray(env.get_state()['states']).tobytes()).hexdigest()
        torch.manual_seed(scene+1000000)
        return obs, initial_hash
    obs, initial_hash = reset()
    trace = Trace(actor)
    frames, actions = [], []
    success = False
    writer = imageio.get_writer(str(output/'rollout.mp4'), fps=20)
    try:
        for t in range(horizon):
            # Positions and image describe the observation that generates this action.
            pos = extract_graph(env.env).reshape(actor.n, 14)[:, :3]
            with torch.no_grad(): action = policy(ob=obs)
            if not np.isfinite(action).all(): raise ValueError('Nonfinite action')
            writer.append_data(env.env.sim.render(480, 360, camera_name='agentview')[::-1].copy())
            frames.append(dict(step=t, positions=pos.round(6).tolist(),
                messages=[np.linalg.norm(m, axis=-1).round(5).tolist() for m in trace.messages],
                memory=trace.hidden.round(5).tolist(), change=trace.change.round(5).tolist(),
                reset=trace.reset, terminal=False))
            actions.append(np.asarray(action).copy())
            obs, reward, done, _ = env.step(action)
            success = bool(env.is_success()['task'])
            if success or done: break
        # Final image/geometry: last computed memory is held, explicitly labeled.
        pos = extract_graph(env.env).reshape(actor.n, 14)[:, :3]
        writer.append_data(env.env.sim.render(480,360,camera_name='agentview')[::-1].copy())
        frames.append(dict(frames[-1], step=len(actions), positions=pos.round(6).tolist(), terminal=True, reset=False))
    finally:
        writer.close(); trace.close()
    action_array = np.asarray(actions)
    info = dict(scene=scene, training_seed=cfg['train']['seed'], checkpoint=Path(checkpoint).name,
        checkpoint_sha256=digest(checkpoint), success=success, steps=len(actions), fps=20,
        initial_state_sha256=initial_hash, action_sha256=hashlib.sha256(action_array.tobytes()).hexdigest(),
        native_action_parity=None, physics_error=None, diagnostic_alignment='Pre-action observation; final frame holds last memory',
        names=actor.core.spec['names'], edges=actor.core.spec['edges'], frames=frames)
    if verify:
        obs, second_hash = reset(); native = []
        for t in range(horizon):
            with torch.no_grad(): action = policy(ob=obs)
            native.append(np.asarray(action).copy())
            obs, reward, done, _ = env.step(action)
            native_success = bool(env.is_success()['task'])
            if native_success or done: break
        assert second_hash == initial_hash
        assert np.array_equal(np.asarray(native), action_array), 'Tracing/rendering changed actions'
        assert native_success == success
        info['native_action_parity'] = True
    (output/'trace.json').write_text(json.dumps(info, separators=(',', ':')))
    html = Path(__file__).with_name('temporal_playback.html').read_text()
    html = html.replace('__TRACE_DATA__', json.dumps(info, separators=(',', ':')).replace('</', '<\\/'))
    html = html.replace('__VIDEO_DATA__', base64.b64encode((output/'rollout.mp4').read_bytes()).decode())
    (output/'playback.html').write_text(html)
    print(json.dumps({k:v for k,v in info.items() if k not in ('frames','edges','names')}, indent=2))
    return output/'playback.html'


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('output')
    p.add_argument('--scene',type=int,default=950000);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    if not 0 <= a.scene < 2**32-1000000: p.error('Scene must be between 0 and 4293967295')
    record(a.checkpoint,a.output,a.scene,a.verify)
