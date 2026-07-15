import os
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mlp_extractor import _build_mlp, _ACTIVATIONS, _NORMALIZATIONS, FeatureExtractor
from rnn_extractor import RNNFeatureExtractor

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
GROUP_INDICES = [list(gi) for gi in _d['group_indices']]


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
