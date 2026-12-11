"""Optional global L2 clipping, applied before Adam without changing inference."""
import math
import torch


def validate_cap(cap):
    if cap is not None and (not math.isfinite(cap) or cap <= 0):
        raise ValueError("max_grad_norm must be finite and positive, or None")


def clipped_step(net, optim, loss, cap):
    validate_cap(cap)
    if cap is None:
        raise ValueError("clipped_step requires a clipping threshold")
    optim.zero_grad()
    loss.backward()
    params = list(net.parameters())
    torch.nn.utils.clip_grad_norm_(params, cap, error_if_nonfinite=True)
    # Preserve robomimic's logged metric: SUM OF SQUARED gradient norms,
    # measured after clipping (not the pre-clipping global L2 norm).
    squared_norm = sum(p.grad.data.norm(2).pow(2).item()
                       for p in params if p.grad is not None)
    optim.step()
    return squared_norm
