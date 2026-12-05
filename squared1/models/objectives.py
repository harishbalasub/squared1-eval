"""MimicGen graph adaptations; not the papers' visual-control architectures."""
import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ('svreg',)

class SVReg(nn.Module):
    def __init__(self, projections=256):
        super().__init__()
        self.projections = projections

    def forward(self, values):
        x = values.reshape(-1, values.shape[-1]).float()
        directions = F.normalize(torch.randn(x.shape[-1], self.projections, device=x.device), dim=0)
        std = ((x @ directions).var(dim=0, unbiased=False) + 1e-8).sqrt()
        return F.relu(1 - std).square().mean()


@torch.no_grad()
def diagnostics(h):
    x = h.flatten(0, 1).float()
    xc = x - x.mean(0)
    eig = torch.linalg.eigvalsh(xc.T @ xc / max(len(x)-1, 1)).clamp_min(0)
    p = eig / eig.sum().clamp_min(1e-12)
    return dict(effective_rank=(-(p * p.clamp_min(1e-12).log()).sum()).exp(),
                centered_energy=xc.square().sum()/x.square().sum().clamp_min(1e-12),
                mean_std=xc.square().mean(0).sqrt().mean())


class Auxiliary(nn.Module):
    def __init__(self, variant, dimension=128, action_dim=7, reg_weight=1., slow_weight=1., sadl_weight=.01):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        self.reg_weight = reg_weight
        self.slow_weight = slow_weight
        self.predictor = nn.GRU(dimension + action_dim, dimension, batch_first=True)
        self.output = nn.Linear(dimension, dimension)
        # Inactive gate retained solely for exact archived checkpoint/RNG compatibility.
        self.gate = nn.Parameter(torch.full((dimension,), .1))
        self.reg = SVReg()
    def predict(self, z, actions):
        out, _ = self.predictor(torch.cat([z, actions], -1))
        delta = self.output(out)
        return delta

    def forward(self, h, actions, target=None, supply=None):
        z = h
        prediction = self.predict(z[:, :-1], actions[:, :-1])
        future = target[:, 1:] if target is not None else z[:, 1:]
        pred = F.mse_loss(prediction, future)
        reg = self.reg(z)
        slow = z.new_zeros(())
        loss = pred + self.reg_weight * reg + self.slow_weight * slow
        metrics = dict(prediction=pred, regularizer=reg, slowness=slow)
        metrics['auxiliary'] = loss
        return loss, metrics
