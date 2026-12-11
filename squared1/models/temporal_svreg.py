"""Joint temporal BC, action-conditioned prediction, and SVReg training."""
import torch
from torch import nn
from torch import distributions as D
from robomimic.config.bc_config import BCConfig
from robomimic.algo import register_algo_factory_func
from robomimic.algo.bc import BC_RNN_GMM, algo_config_to_class
from .graph import CartesianGraphCore, KEY
from .objectives import Auxiliary, diagnostics
from squared1.gradient_clipping import clipped_step, validate_cap

class TemporalConfig(BCConfig):
    ALGO_NAME = 'bc'
    def algo_config(self):
        super().algo_config()
        self.algo.node_temporal = True
        self.algo.max_grad_norm = None
        self.algo.jepa.variant = "svreg"
        self.algo.jepa.aux_weight = 1.
        self.algo.jepa.reg_weight = 1.
        self.algo.jepa.slow_weight = 1.

@register_algo_factory_func('bc')
def factory(config):
    if config.get('node_temporal', False):
        return NodeTemporalBC, {}
    return algo_config_to_class(config)

class NodeActor(nn.Module):
    def __init__(self, obs_shapes, ac_dim, cfg, obs_cfg):
        super().__init__()
        self.core = CartesianGraphCore(input_shape=obs_shapes[KEY], **dict(obs_cfg.encoder.low_dim.core_kwargs))
        self.n = self.core.n
        self.hidden = cfg.rnn.hidden_dim
        assert self.hidden == 64 and cfg.rnn.num_layers == 1 and cfg.rnn.rnn_type == 'GRU'
        self.temporal = nn.GRU(64, self.hidden, batch_first=True)
        self.ac_dim = ac_dim
        self.num_modes = cfg.gmm.num_modes
        self.min_std = cfg.gmm.min_std
        self.low_noise_eval = cfg.gmm.low_noise_eval
        assert cfg.gmm.std_activation == 'softplus' and not cfg.actor_layer_dims
        self.mean = nn.Linear(128, self.num_modes * ac_dim)
        self.scale = nn.Linear(128, self.num_modes * ac_dim)
        self.logits = nn.Linear(128, self.num_modes)

    def get_rnn_init_state(self, batch_size, device):
        return torch.zeros(1, batch_size * self.n, self.hidden, device=device)

    def forward_train(self, obs_dict, goal_dict=None, rnn_init_state=None, return_state=False, return_features=False):
        assert not goal_dict
        x = obs_dict[KEY]
        b, t = x.shape[:2]
        h = self.core.forward_nodes(x.flatten(0, 1)).reshape(b, t, self.n, 64)
        h = h.permute(0, 2, 1, 3).reshape(b*self.n, t, 64)
        h, state = self.temporal(h, rnn_init_state)
        h = h.reshape(b, self.n, t, 64).permute(0, 2, 1, 3)
        pooled = torch.cat([h[:, :, self.core.spec['eef']], h[:, :, self.core.spec['scene']].mean(2), h.mean(2)], -1)
        z = self.core.readout(pooled)
        means = self.mean(z).reshape(b, t, self.num_modes, self.ac_dim).tanh()
        scales = self.scale(z).reshape_as(means)
        scales = torch.ones_like(means)*1e-4 if self.low_noise_eval and not self.training else torch.nn.functional.softplus(scales)+self.min_std
        dist = D.MixtureSameFamily(D.Categorical(logits=self.logits(z)), D.Independent(D.Normal(means, scales), 1))
        if return_features: return dist, z
        return (dist, state) if return_state else dist

    def forward(self, obs_dict, goal_dict=None, rnn_init_state=None, return_state=False):
        dist, state = self.forward_train(obs_dict, goal_dict, rnn_init_state, True)
        action = dist.sample()
        return (action, state) if return_state else action

    def forward_step(self, obs_dict, goal_dict=None, rnn_state=None):
        action, state = self.forward({k:v[:, None] for k,v in obs_dict.items()}, goal_dict, rnn_state, True)
        return action[:, 0], state

class NodeTemporalBC(BC_RNN_GMM):
    def _create_networks(self):
        validate_cap(self.algo_config.get("max_grad_norm", None))
        assert not self.goal_shapes
        self.nets = nn.ModuleDict({'policy': NodeActor(self.obs_shapes, self.ac_dim, self.algo_config, self.obs_config)}).float().to(self.device)
        self._rnn_hidden_state = None
        self._rnn_horizon = self.algo_config.rnn.horizon
        self._rnn_counter = 0
        self._rnn_is_open_loop = False
        self._updates = 0
        self.variant = self.algo_config.jepa.variant
        with torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type == 'cuda' else []):
            self.nets['policy'].add_module('jepa_aux', Auxiliary(self.variant,
                reg_weight=self.algo_config.jepa.reg_weight,
                slow_weight=self.algo_config.jepa.slow_weight).to(self.device))

    def _forward_training(self, batch):
        dist, z = self.nets['policy'].forward_train(batch['obs'], batch['goal_obs'], return_features=True)
        predictions = dict(log_probs=dist.log_prob(batch['actions']))
        with torch.random.fork_rng(devices=[self.device.index or 0] if self.device.type == 'cuda' else []):
            torch.manual_seed(int(self.global_config.train.seed)+100000+self._updates)
            _, metrics = self.nets['policy'].jepa_aux(z, batch['actions'])
        predictions.update({f'jepa_{k}':v for k,v in metrics.items()})
        if self._updates % 100 == 0:
            predictions.update({f'encoder_{k}':v for k,v in diagnostics(z).items()})
        return predictions

    def _compute_losses(self, predictions, batch):
        losses = super()._compute_losses(predictions, batch)
        losses['bc_nll'] = losses['action_loss']
        losses['action_loss'] = losses['action_loss'] + self.algo_config.jepa.aux_weight*predictions['jepa_auxiliary']
        losses.update({k:v for k,v in predictions.items() if k.startswith(('jepa_', 'encoder_'))})
        return losses

    def log_info(self, info):
        log = super().log_info(info)
        for k,v in info['losses'].items():
            if k.startswith(('jepa_', 'encoder_')) or k == 'bc_nll': log[k] = v.item()
        return log

    def _train_step(self, losses):
        if not torch.isfinite(losses['action_loss']):
            raise FloatingPointError('Nonfinite BC loss')
        cap = self.algo_config.get('max_grad_norm', None)
        if cap is None:
            info = super()._train_step(losses)
        else:
            # jepa_aux is registered under policy: clip the combined objective
            # across encoder, recurrent policy, action head and predictor once.
            info = {'policy_grad_norms': clipped_step(
                self.nets['policy'], self.optimizers['policy'], losses['action_loss'], cap)}
        self._updates += 1
        return info
