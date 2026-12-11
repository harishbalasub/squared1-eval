import copy
from unittest.mock import patch

import pytest
import torch
from robomimic.utils.torch_utils import backprop_for_loss
from robomimic.algo.bc import BC_RNN_GMM
from squared1.gradient_clipping import clipped_step, validate_cap
from squared1.models.temporal_bc import NodeTemporalBC
from squared1.models.temporal_svreg import NodeTemporalBC as SVReg


@pytest.mark.parametrize('scale', [0.001, 1000.0])
def test_matches_archived_clipping_update(scale):
    torch.manual_seed(7)
    a = torch.nn.Linear(3, 2)
    b = copy.deepcopy(a)
    oa = torch.optim.Adam(a.parameters(), lr=0.001)
    ob = torch.optim.Adam(b.parameters(), lr=0.001)
    for _ in range(3):
        x = torch.ones(4, 3)
        got = clipped_step(a, oa, scale * a(x).square().sum(), 10.0)
        expected = backprop_for_loss(b, ob, scale * b(x).square().sum(), max_grad_norm=10.0)
        assert got == expected
        assert got <= 100.001
        for p, q in zip(a.parameters(), b.parameters()):
            assert torch.equal(p, q)


@pytest.mark.parametrize('cap', [0., -1., float('inf'), float('nan')])
def test_invalid_cap(cap):
    with pytest.raises(ValueError):
        validate_cap(cap)


def test_nonfinite_gradient_does_not_update_parameters():
    net = torch.nn.Linear(1, 1, bias=False)
    net.weight.data.zero_()
    before = net.weight.detach().clone()
    opt = torch.optim.Adam(net.parameters())
    loss = net.weight.sqrt().sum()  # finite loss, infinite gradient
    with pytest.raises(RuntimeError):
        clipped_step(net, opt, loss, 10.)
    assert torch.equal(net.weight, before)
    assert not opt.state


@pytest.mark.parametrize('cls', [NodeTemporalBC, SVReg])
@pytest.mark.parametrize('config', [{}, {'max_grad_norm': None}])
def test_default_and_legacy_configs_use_original_train_step(config, cls):
    algo = cls.__new__(cls)
    algo._updates = 0
    algo.algo_config = config
    losses = {'action_loss': torch.tensor(1.)}
    with patch.object(BC_RNN_GMM, '_train_step', return_value={'sentinel': True}) as original:
        assert algo._train_step(losses) == {'sentinel': True}
        original.assert_called_once_with(losses)


def test_temporal_train_step_applies_cap():
    algo = NodeTemporalBC.__new__(NodeTemporalBC)
    algo.algo_config = {'max_grad_norm': 10.}
    net = torch.nn.Linear(1, 1, bias=False)
    net.weight.data.fill_(1.)
    algo.nets = {'policy': net}
    algo.optimizers = {'policy': torch.optim.SGD(net.parameters(), lr=.01)}
    out = algo._train_step({'action_loss': 1000 * net.weight.square().sum()})
    assert out['policy_grad_norms'] == pytest.approx(100.)
    assert net.weight.item() == pytest.approx(.9)


def test_svreg_combined_loss_clips_policy_and_auxiliary_together():
    algo = SVReg.__new__(SVReg)
    algo._updates = 0
    algo.algo_config = {'max_grad_norm': 10.}
    net = torch.nn.Linear(1, 1, bias=False)
    net.add_module('jepa_aux', torch.nn.Linear(1, 1, bias=False))
    for p in net.parameters():
        p.data.fill_(1.)
    algo.nets = {'policy': net}
    algo.optimizers = {'policy': torch.optim.SGD(net.parameters(), lr=.01)}
    bc_loss = 300 * net.weight.sum()
    auxiliary_loss = 400 * net.jepa_aux.weight.sum()
    out = algo._train_step({'action_loss': bc_loss + auxiliary_loss})
    assert out['policy_grad_norms'] == pytest.approx(100.)
    assert net.weight.item() == pytest.approx(.94)
    assert net.jepa_aux.weight.item() == pytest.approx(.92)
    assert algo._updates == 1
