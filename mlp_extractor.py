import torch
import torch.nn as nn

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


class FeatureExtractor(nn.Module):
    def __init__(self, window_size, group_indices,
                 branch_hidden=(64, 48), dropout=0.3,
                 activation='relu', normalization='batch'):
        super().__init__()
        self.window_size = window_size
        self.group_indices = group_indices
        self.num_groups = len(group_indices)
        self.branch_output_dim = branch_hidden[-1]

        self.branches = nn.ModuleList()
        for gi in group_indices:
            input_dim = window_size * len(gi)
            self.branches.append(
                _build_mlp(input_dim, list(branch_hidden),
                           dropout, activation, normalization)
            )

    def forward(self, x):
        B = x.size(0)
        if x.dim() == 2:
            x = x.view(B, self.window_size, -1)

        branch_outs = []
        for i, branch in enumerate(self.branches):
            gi = self.group_indices[i]
            g = x[:, :, gi]
            g_flat = g.reshape(B, -1)
            branch_outs.append(branch(g_flat))

        return torch.cat(branch_outs, dim=-1)

    @property
    def output_dim(self):
        return self.num_groups * self.branch_output_dim
