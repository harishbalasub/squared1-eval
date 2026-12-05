import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
"""Evaluate a fixed checkpoint on fresh, paired reset seeds after model selection."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import mimicgen
import numpy as np
import torch
import robomimic.utils.file_utils as FileUtils


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=950000)
    p.add_argument("--video-dir")
    p.add_argument("--video-episodes", type=int, default=1)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(2)
    # These checkpoints were produced by our own training run.
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg_for_model=json.loads(ckpt['config'])
    if cfg_for_model['algo'].get('node_temporal'):
        if 'jepa' in cfg_for_model['algo']:
            assert cfg_for_model['algo']['jepa']['variant']=='svreg'
            from .models import temporal_svreg
        else:
            from .models import temporal_bc
    policy, _ = FileUtils.policy_from_checkpoint(ckpt_dict=ckpt, device=torch.device("cuda"))
    env, _ = FileUtils.env_from_checkpoint(ckpt_dict=ckpt, render_offscreen=bool(a.video_dir))
    cfg = json.loads(ckpt["config"])
    horizon = cfg["experiment"]["rollout"]["horizon"]
    results = []
    for i in range(a.episodes):
        seed = a.seed_start + i
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        policy.start_episode()
        obs = env.reset()
        initial = env.get_state()
        # Separate policy sampling RNG from reset randomness for paired initial scenes.
        torch.manual_seed(seed + 1000000)
        success, reward, error, steps = False, 0., None, 0
        first_piece = False
        writer = None
        video_path = None
        if a.video_dir and i < a.video_episodes:
            import imageio.v2 as imageio
            video_dir = Path(a.video_dir)
            video_dir.mkdir(parents=True, exist_ok=True)
            video_path = video_dir / f"seed_{seed}.mp4"
            if video_path.exists(): raise FileExistsError(video_path)
            writer = imageio.get_writer(str(video_path), fps=10)
        def record_frame():
            if writer is not None:
                # Diagnostic rendering only; frames never enter the policy.
                frames = [env.env.sim.render(256,256,camera_name=c)[::-1].copy()
                          for c in ("agentview", "robot0_eye_in_hand")]
                writer.append_data(np.concatenate(frames, axis=1))
        try:
            record_frame()
            for steps in range(1, horizon + 1):
                with torch.no_grad():
                    action = policy(ob=obs)
                if not np.isfinite(action).all():
                    raise ValueError("Non-finite policy action")
                obs, r, done, _ = env.step(action)
                if steps % 2 == 0: record_frame()
                reward += r
                success = bool(env.is_success()["task"])
                if hasattr(env.env, "_get_partial_task_metrics"):
                    first_piece |= bool(env.env._get_partial_task_metrics().get("first_piece_assembled", False))
                if success or done:
                    break
        except env.rollout_exceptions as exc:
            error = str(exc)
        finally:
            if writer is not None: writer.close()
        results.append(dict(seed=seed, success=success, steps=steps, reward=float(reward),
            first_piece_assembled=first_piece, physics_error=error, video=str(video_path) if video_path else None,
            initial_state_sha256=hashlib.sha256(np.asarray(initial["states"]).tobytes()).hexdigest()))
        successes = sum(x["success"] for x in results)
        n = len(results)
        phat, z = successes / n, 1.96
        center = (phat + z*z/(2*n)) / (1+z*z/n)
        half = z * np.sqrt(phat*(1-phat)/n + z*z/(4*n*n)) / (1+z*z/n)
        report = dict(checkpoint=a.checkpoint, horizon=horizon, requested=a.episodes,
            completed=n, successes=successes, success_rate=phat,
            wilson95=[center-half, center+half], episodes=results)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2))
        temporary.replace(output)
        print(f"Evaluation {n}/{a.episodes}: {successes}/{n}", flush=True)



if __name__=="__main__":
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    main()
