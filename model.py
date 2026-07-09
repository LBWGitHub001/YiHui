import torch
import torch.nn as nn

from dataset import GROUP_INDICES, FEAT_PER_GROUP
from config import BRANCH_HIDDEN, MERGE_HIDDEN, DROPOUT, NUM_CLASSES


def _build_mlp(input_dim, hidden_dims, dropout=DROPOUT):
    layers = []
    prev_dim = input_dim
    for h_dim in hidden_dims[:-1]:
        layers.append(nn.Linear(prev_dim, h_dim))
        layers.append(nn.BatchNorm1d(h_dim))
        layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev_dim = h_dim
    layers.append(nn.Linear(prev_dim, hidden_dims[-1]))
    return nn.Sequential(*layers)


class MultiBranchMLP(nn.Module):
    """
    4 分支架构:
      - 加速度分支: 提取 X/Y/Z 加速度幅值特征
      - 速度分支:   提取 X/Y/Z 速度幅值特征
      - 脉冲系数分支: 提取 X/Y/Z 脉冲系数统计特征
      - 速度RMS分支: 提取 X/Y/Z 速度RMS统计特征
      各分支输出拼接后, 经融合 MLP 得到最终逐点预测.
    """
    def __init__(self, window_size,
                 branch_hidden=BRANCH_HIDDEN,
                 merge_hidden=MERGE_HIDDEN,
                 dropout=DROPOUT):
        super().__init__()
        self.window_size = window_size
        branch_input_dim = window_size * FEAT_PER_GROUP
        self.branch_output_dim = branch_hidden[-1]

        self.branches = nn.ModuleList([
            _build_mlp(branch_input_dim,
                       list(branch_hidden) + [self.branch_output_dim],
                       dropout)
            for _ in range(len(GROUP_INDICES))
        ])

        merge_input_dim = len(GROUP_INDICES) * self.branch_output_dim
        merge_dims = list(merge_hidden) + [window_size * NUM_CLASSES]
        self.merger = _build_mlp(merge_input_dim, merge_dims, dropout)

        self.group_cols = [torch.tensor(gi, dtype=torch.long)
                           for gi in GROUP_INDICES]
        self.register_buffer('_group0', self.group_cols[0], persistent=False)
        self.register_buffer('_group1', self.group_cols[1], persistent=False)
        self.register_buffer('_group2', self.group_cols[2], persistent=False)
        self.register_buffer('_group3', self.group_cols[3], persistent=False)

    def forward(self, x):
        batch_size = x.size(0)
        x_2d = x.view(batch_size, self.window_size, -1)

        branch_outs = []
        for i, branch in enumerate(self.branches):
            g = x_2d[:, :, self.group_cols[i]]
            g_flat = g.reshape(batch_size, -1)
            feat = branch(g_flat)
            branch_outs.append(feat)

        merged = torch.cat(branch_outs, dim=-1)
        out = self.merger(merged)
        return out.view(batch_size, self.window_size, NUM_CLASSES)
