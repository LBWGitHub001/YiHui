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
      hidden_dims 是全部层的维度列表，最后一维是输出维度。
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


class FeatureExtractor(nn.Module):
    """
    多分支特征提取器 — 每个物理模态独立 MLP 提取特征。

    输入 (B, ws*N) 或 (B, ws, N) → 各分支展平 → 独立 MLP → concat 输出

    分支分组由 group_indices 定义，每组对应一种传感器模态
    (加速度幅值 / 速度幅值 / 脉冲系数 / 速度RMS 等)。
    """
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


class DetectionHead(nn.Module):
    """
    检测头 — MLP 将特征映射到逐时间步分类 logits。

    输入 (B, feature_dim) → MLP → 输出 (B, window_size, num_classes)
    """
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
    """
    完整敲击检测模型: FeatureExtractor + DetectionHead

      输入 (B, ws*12)
        ├── FeatureExtractor: 多分支 MLP 提取各模态特征
        └── DetectionHead:    MLP 融合 → 逐点 2 分类 logits
                               输出 (B, ws, num_classes)

    分支数量、分组方式、层数和维度均可配置。
    """
    def __init__(self, window_size,
                 branch_hidden=BRANCH_HIDDEN,
                 merge_hidden=MERGE_HIDDEN,
                 dropout=DROPOUT,
                 activation='relu',
                 normalization='batch',
                 group_indices=None,
                 num_classes=NUM_CLASSES):
        super().__init__()
        self.window_size = window_size
        self.num_classes = num_classes

        gi = group_indices if group_indices is not None else GROUP_INDICES

        self.feature_extractor = FeatureExtractor(
            window_size=window_size, group_indices=gi,
            branch_hidden=branch_hidden, dropout=dropout,
            activation=activation, normalization=normalization,
        )

        self.detection_head = DetectionHead(
            input_dim=self.feature_extractor.output_dim,
            window_size=window_size, merge_hidden=merge_hidden,
            num_classes=num_classes, dropout=dropout,
            activation=activation, normalization=normalization,
        )

        self.register_buffer('group_cols_0',
                             torch.tensor(gi[0], dtype=torch.long),
                             persistent=False)

    def forward(self, x):
        feats = self.feature_extractor(x)
        return self.detection_head(feats)
