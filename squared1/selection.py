"""Pair selection reset seeds and isolate rollouts from the training RNG."""
import random
import numpy as np
import torch
import robomimic.utils.train_utils as T

_original_rollout = T.run_rollout
_count = 0

def paired_rollout(*args, **kwargs):
    global _count
    seed = 960000 + (_count % 50)
    _count += 1
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            return _original_rollout(*args, **kwargs)
    finally:
        random.setstate(py_state); np.random.set_state(np_state)

T.run_rollout = paired_rollout
