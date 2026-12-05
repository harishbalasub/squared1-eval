"""Cartesian robot/scene encoder and shared simulator observation adapter.

Only current poses and gripper coordinates are read. No rewards, task phase,
success predicates, future states, or demonstration actions enter the graph.
"""
import numpy as np
import torch
from torch import nn
from robomimic.models.obs_core import EncoderCore
from robomimic.envs.env_robosuite import EnvRobosuite
import robomimic.utils.obs_utils as ObsUtils

KEY = 'cartesian_graph'
WIDTH = 14  # xyz, rotation matrix (9), finger coordinates (eef node only)


def graph_spec(task):
    if task not in ('square_d1', 'Square_D1'): raise ValueError(task)
    square = True
    names = ['robot0_base'] + [f'robot0_link{i}' for i in range(8)] + [
        'robot0_right_hand', 'gripper0_leftfinger', 'gripper0_rightfinger',
        'site:gripper0_grip_site', 'site:table_top']
    types = [0] + [1]*8 + [2, 3, 3, 4, 5]
    names += ['SquareNut_main', 'peg1']
    types += [6, 7]
    scene = [14, 15]
    roles = np.zeros((len(names), 3), dtype=int)
    roles[13, 1] = 1
    roles[14, 0] = 1
    roles[15, 2] = 1
    compatible = [(14, 15)]
    # Multi-hot relation types: kinematic, interaction, compatible assembly, support.
    edges = {}
    def add(a, b, relation):
        for src, dst in ((a, b), (b, a)):
            edges.setdefault((src, dst), [0]*4)[relation] = 1
    for i in range(9):
        add(i, i+1, 0)
    for i in (10, 11, 12):
        add(9, i, 0)
    for obj in scene:
        for robot in (9, 10, 11, 12):
            add(robot, obj, 1)
        add(13, obj, 3)
        for other in scene:
            if obj < other:
                add(obj, other, 1)
    for a, b in compatible:
        add(a, b, 2)
    return dict(names=names, types=types, roles=roles.tolist(), scene=scene, eef=12,
                edges=[[a, b, *rel] for (a, b), rel in sorted(edges.items())])


def extract_graph(env, spec=None):
    """Same function for recorded-state preprocessing and live rollouts."""
    spec = graph_spec(type(env).__name__) if spec is None else spec
    m, d = env.sim.model, env.sim.data
    rows = []
    for name in spec['names']:
        if name.startswith('site:'):
            idx = m.site_name2id(name[5:]); pos, rot = d.site_xpos[idx], d.site_xmat[idx]
        else:
            idx = m.body_name2id(name); pos, rot = d.body_xpos[idx], d.body_xmat[idx]
        rows.append(np.concatenate([pos, np.asarray(rot).reshape(9), np.zeros(2)]))
    rows = np.asarray(rows, dtype=np.float32)
    rows[spec['eef'], 12:] = d.qpos[env.robots[0]._ref_gripper_joint_pos_indexes]
    if not np.isfinite(rows).all():
        raise ValueError('Nonfinite graph')
    return rows.reshape(-1)


_original_get_observation = EnvRobosuite.get_observation

def _graph_observation(self, di=None):
    obs = _original_get_observation(self, di)
    if KEY in (ObsUtils.OBS_KEYS_TO_MODALITIES or {}):
        obs[KEY] = extract_graph(self.env)
    return obs

EnvRobosuite.get_observation = _graph_observation


class CartesianGraphCore(EncoderCore):
    """Three rounds of typed message passing, then eef/scene/global readout.

    Spatial operations only; node-wise GRU is applied before pooling by the actor.
    """
    def __init__(self, input_shape, task, hidden=64, layers=3, feature_dimension=128):
        super().__init__(input_shape)
        self.spec = graph_spec(task)
        self.n = len(self.spec['names'])
        assert list(input_shape) == [self.n*WIDTH], input_shape
        self.feature_dimension = feature_dimension
        edges = torch.tensor(self.spec['edges'])
        self.register_buffer('src', edges[:, 0].long())
        self.register_buffer('dst', edges[:, 1].long())
        self.register_buffer('relations', edges[:, 2:].float())
        self.register_buffer('types', torch.tensor(self.spec['types']))
        self.register_buffer('roles', torch.tensor(self.spec['roles']).float())
        self.register_buffer('degree', torch.bincount(self.dst, minlength=self.n).clamp_min(1).float())
        self.type_embedding = nn.Embedding(11, 16)
        self.node = nn.Sequential(nn.Linear(WIDTH+16+3, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.messages = nn.ModuleList([nn.Sequential(nn.Linear(2*hidden+17, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.updates = nn.ModuleList([nn.Sequential(nn.Linear(2*hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden)) for _ in range(layers)])
        self.readout = nn.Sequential(nn.Linear(3*hidden, feature_dimension), nn.ReLU())

    def output_shape(self, input_shape=None):
        return [self.feature_dimension]

    def forward(self, inputs):
        return self.forward_with_pool(inputs)[0]

    def forward_nodes(self, inputs):
        x = inputs.reshape(-1, self.n, WIDTH)
        # Base-centered Cartesian coordinates; orientations stay in world axes.
        pos = x[:, :, :3] - x[:, :1, :3]
        node = torch.cat([pos, x[:, :, 3:], self.type_embedding(self.types).expand(len(x), -1, -1),
                          self.roles.expand(len(x), -1, -1)], -1)
        h = self.node(node)
        delta = pos[:, self.src] - pos[:, self.dst]
        rotations = x[:, :, 3:12].reshape(-1, self.n, 3, 3)
        relrot = (rotations[:, self.dst].transpose(-1, -2) @ rotations[:, self.src]).flatten(-2)
        edge = torch.cat([delta, delta.norm(dim=-1, keepdim=True), relrot,
                          self.relations.expand(len(x), -1, -1)], -1)
        for message, update in zip(self.messages, self.updates):
            msg = message(torch.cat([h[:, self.src], h[:, self.dst], edge], -1))
            agg = torch.zeros_like(h).index_add(1, self.dst, msg) / self.degree[None, :, None]
            h = h + update(torch.cat([h, agg], -1))
        return h

    def forward_with_pool(self, inputs):
        h = self.forward_nodes(inputs)
        pooled = torch.cat([h[:, self.spec['eef']], h[:, self.spec['scene']].mean(1), h.mean(1)], -1)
        return self.readout(pooled), pooled
