import os
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_CFG = yaml.safe_load(open(Path(os.environ.get('YH_CONFIG_PATH',
                         Path(__file__).parent / 'config.yaml'))))

_m = _CFG['model']
BRANCH_HIDDEN = tuple(_m['branch_hidden'])
MERGE_HIDDEN = tuple(_m['merge_hidden'])
DROPOUT = float(_m['dropout'])
NUM_CLASSES = int(_m['num_classes'])
BACKBONE = str(_m.get('backbone', 'rnn'))
RNN_TYPE = str(_m.get('rnn_type', 'gru'))
RNN_HIDDEN = int(_m.get('rnn_hidden', 128))
RNN_LAYERS = int(_m.get('rnn_layers', 2))
RNN_BIDIRECTIONAL = bool(_m.get('rnn_bidirectional', True))

_d = _CFG['data']
GROUP_NAMES = list(_d['group_names'])
GROUP_INDICES = [list(gi) for gi in _d['group_indices']]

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


class RNNFeatureExtractor(nn.Module):
    def __init__(self, window_size, group_indices,
                 rnn_type='gru', hidden_dim=128, num_layers=2,
                 dropout=0.3, bidirectional=True):
        super().__init__()
        self.window_size = window_size
        input_features = sum(len(gi) for gi in group_indices)

        rnn_cls = nn.GRU if rnn_type == 'gru' else nn.LSTM
        self.rnn = rnn_cls(
            input_size=input_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True,
        )
        self.rnn_type = rnn_type
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self._output_dim = hidden_dim * (2 if bidirectional else 1)

    def _extract_hidden(self, h_n):
        if self.rnn_type == 'lstm':
            h_n = h_n[0]
        if self.bidirectional:
            forward_h = h_n[-2, :, :]
            backward_h = h_n[-1, :, :]
            return torch.cat([forward_h, backward_h], dim=-1)
        return h_n[-1]

    def forward_stateful(self, x, h0=None):
        B = x.size(0)
        if x.dim() == 2:
            x = x.view(B, self.window_size, -1)
        out, h_n = self.rnn(x, h0)
        return self._extract_hidden(h_n), h_n

    def forward(self, x):
        feats, _ = self.forward_stateful(x, h0=None)
        return feats

    @property
    def output_dim(self):
        return self._output_dim


class DetectionHead(nn.Module):
    def __init__(self, input_dim, window_size, merge_hidden=(128, 64),
                 num_classes=2, dropout=0.3, activation='relu',
                 normalization='batch'):
        super().__init__()
        self.window_size = window_size
        self.num_classes = num_classes

        dims = list(merge_hidden) + [window_size * num_classes]
        self.mlp = _build_mlp(input_dim, dims, dropout, activation, normalization)

    def forward(self, x):
        out = self.mlp(x)
        return out.view(x.size(0), self.window_size, self.num_classes)


class MultiBranchMLP(nn.Module):
    def __init__(self, window_size,
                 branch_hidden=BRANCH_HIDDEN,
                 merge_hidden=MERGE_HIDDEN,
                 dropout=DROPOUT,
                 activation='relu',
                 normalization='batch',
                 group_indices=None,
                 num_classes=NUM_CLASSES,
                 backbone=BACKBONE,
                 rnn_type=RNN_TYPE,
                 rnn_hidden=RNN_HIDDEN,
                 rnn_layers=RNN_LAYERS,
                 rnn_bidirectional=RNN_BIDIRECTIONAL):
        super().__init__()
        self.window_size = window_size
        self.num_classes = num_classes

        gi = group_indices if group_indices is not None else GROUP_INDICES

        if backbone == 'rnn':
            self.feature_extractor = RNNFeatureExtractor(
                window_size=window_size, group_indices=gi,
                rnn_type=rnn_type, hidden_dim=rnn_hidden,
                num_layers=rnn_layers, dropout=dropout,
                bidirectional=rnn_bidirectional,
            )
        else:
            self.feature_extractor = FeatureExtractor(
                window_size=window_size, group_indices=gi,
                branch_hidden=branch_hidden, dropout=dropout,
                activation=activation, normalization=normalization,
            )

        feat_dim = self.feature_extractor.output_dim

        self.head_knock = DetectionHead(
            input_dim=feat_dim, window_size=window_size,
            merge_hidden=merge_hidden, num_classes=2,
            dropout=dropout, activation=activation,
            normalization=normalization,
        )

        self.head_vibration = DetectionHead(
            input_dim=feat_dim, window_size=window_size,
            merge_hidden=merge_hidden, num_classes=2,
            dropout=dropout, activation=activation,
            normalization=normalization,
        )

        self.register_buffer('group_cols_0',
                             torch.tensor(gi[0], dtype=torch.long),
                             persistent=False)

    def forward_heads(self, x):
        feats = self.feature_extractor(x)
        return self.head_knock(feats), self.head_vibration(feats)

    def forward_stateful(self, x, h0=None):
        if hasattr(self.feature_extractor, 'forward_stateful'):
            feats, h = self.feature_extractor.forward_stateful(x, h0)
            return self.head_knock(feats), self.head_vibration(feats), h
        logits_1, logits_2 = self.forward_heads(x)
        return logits_1, logits_2, h0

    def forward(self, x):
        logits_1, logits_2 = self.forward_heads(x)
        prob_knock = F.softmax(logits_1, dim=-1)[..., 1:2]
        prob_vibration = F.softmax(logits_2, dim=-1)[..., 1:2]
        prob_normal = (1.0 - prob_knock - prob_vibration).clamp(min=1e-8)
        probs = torch.cat([prob_normal, prob_knock, prob_vibration], dim=-1)
        return probs / probs.sum(dim=-1, keepdims=True)

    def forward_logits(self, x):
        return torch.softmax(self.forward(x), dim=-1)


def multi_task_loss(logits_1, logits_2, targets):
    labels_1 = (targets == 1).long()
    labels_2 = (targets == 2).long()
    loss_1 = F.cross_entropy(logits_1.view(-1, 2), labels_1.view(-1))
    loss_2 = F.cross_entropy(logits_2.view(-1, 2), labels_2.view(-1))
    return loss_1 + loss_2
