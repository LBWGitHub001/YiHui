import torch
import torch.nn as nn

from dataset import GROUP_INDICES, FEAT_PER_GROUP
from config import BRANCH_HIDDEN, MERGE_HIDDEN, DROPOUT, NUM_CLASSES

_ACTIVATIONS = {
    'relu':        nn.ReLU,
    'gelu':        nn.GELU,
    'leaky_relu':  nn.LeakyReLU,
    'silu':        nn.SiLU,
    'elu':         nn.ELU,
    'tanh':        nn.Tanh,
    'none':        nn.Identity,
}

_NORMALIZATIONS = {
    'batch': lambda d: nn.BatchNorm1d(d),
    'layer': lambda d: nn.LayerNorm(d),
    'none':  lambda d: nn.Identity(),
}


def get_activation(name):
    cls = _ACTIVATIONS.get(name, nn.ReLU)
    if name == 'leaky_relu':
        return cls(negative_slope=0.01)
    if name in ('relu', 'silu', 'elu'):
        return cls(inplace=False)
    return cls()


def get_normalization(name, dim):
    return _NORMALIZATIONS.get(name, lambda d: nn.BatchNorm1d(d))(dim)


def _build_mlp(input_dim, hidden_dims, dropout=0.3,
               activation='relu', normalization='batch'):
    """
    构建可配置 MLP:
      hidden_dims[-1] 是输出维度, hidden_dims[:-1] 是隐藏层维度.
      每层: Linear → Norm → Activation → Dropout
      最后一层仅 Linear.
    """
    layers = []
    prev_dim = input_dim
    for h_dim in hidden_dims[:-1]:
        layers.append(nn.Linear(prev_dim, h_dim))
        layers.append(get_normalization(normalization, h_dim))
        layers.append(get_activation(activation))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev_dim = h_dim
    layers.append(nn.Linear(prev_dim, hidden_dims[-1]))
    return nn.Sequential(*layers)


class MultiBranchMLP(nn.Module):
    """
    多分支 MLP 架构:

      输入 (B, ws*12)
        ├── 分支1 ── 加速度幅值 (X/Y/Z) ── MLP ── feat1
        ├── 分支2 ── 速度幅值   (X/Y/Z) ── MLP ── feat2
        ├── 分支3 ── 脉冲系数   (X/Y/Z) ── MLP ── feat3
        └── 分支4 ── 速度RMS    (X/Y/Z) ── MLP ── feat4
                                          concat
                                       融合 MLP ── 输出 (B, ws, 2)

    分支数量、分组方式、各分支的层数和维度均可配置。
    """
    def __init__(self, window_size,
                 branch_hidden=BRANCH_HIDDEN,
                 merge_hidden=MERGE_HIDDEN,
                 dropout=DROPOUT,
                 activation='relu',
                 normalization='batch',
                 group_indices=None):
        super().__init__()
        self.window_size = window_size

        self.group_indices = (group_indices if group_indices is not None
                              else GROUP_INDICES)
        self.num_groups = len(self.group_indices)
        self.branch_output_dim = branch_hidden[-1]

        self.branches = nn.ModuleList()
        for gi in self.group_indices:
            branch_input_dim = window_size * len(gi)
            self.branches.append(
                _build_mlp(branch_input_dim,
                           list(branch_hidden) + [self.branch_output_dim],
                           dropout, activation, normalization)
            )

        merge_input_dim = self.num_groups * self.branch_output_dim
        merge_dims = list(merge_hidden) + [window_size * NUM_CLASSES]
        self.merger = _build_mlp(merge_input_dim, merge_dims,
                                 dropout, activation, normalization)

        self.register_buffer('group_cols_0',
                             torch.tensor(self.group_indices[0], dtype=torch.long),
                             persistent=False)

    def forward(self, x):
        batch_size = x.size(0)
        x_2d = x.view(batch_size, self.window_size, -1)

        branch_outs = []
        for i, branch in enumerate(self.branches):
            gi = torch.tensor(self.group_indices[i], dtype=torch.long,
                              device=x.device)
            g = x_2d.index_select(-1, gi)
            g_flat = g.reshape(batch_size, -1)
            branch_outs.append(branch(g_flat))

        merged = torch.cat(branch_outs, dim=-1)
        out = self.merger(merged)
        return out.view(batch_size, self.window_size, NUM_CLASSES)
