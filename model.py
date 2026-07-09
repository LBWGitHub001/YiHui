import torch
import torch.nn as nn

from dataset import GROUP_INDICES, FEAT_PER_GROUP


def _build_mlp(input_dim, hidden_dims, dropout=0.3):
    """构建 MLP 序列: Linear + BatchNorm1d + ReLU, 最后一层只有 Linear"""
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
                 branch_hidden=(64, 48),
                 merge_hidden=(128, 64),
                 dropout=0.3):
        super().__init__()
        self.window_size = window_size
        branch_input_dim = window_size * FEAT_PER_GROUP  # ws * 3
        self.branch_output_dim = branch_hidden[-1]        # 48

        self.branches = nn.ModuleList([
            _build_mlp(branch_input_dim,
                       list(branch_hidden) + [self.branch_output_dim],
                       dropout)
            for _ in range(len(GROUP_INDICES))
        ])

        merge_input_dim = len(GROUP_INDICES) * self.branch_output_dim  # 4 * 48 = 192
        merge_dims = list(merge_hidden) + [window_size * 2]
        self.merger = _build_mlp(merge_input_dim, merge_dims, dropout)

        self.group_cols = [torch.tensor(gi, dtype=torch.long)
                           for gi in GROUP_INDICES]
        self.register_buffer('_group0', self.group_cols[0], persistent=False)
        self.register_buffer('_group1', self.group_cols[1], persistent=False)
        self.register_buffer('_group2', self.group_cols[2], persistent=False)
        self.register_buffer('_group3', self.group_cols[3], persistent=False)

    def forward(self, x):
        # x: (batch, window_size * 12)
        batch_size = x.size(0)
        x_2d = x.view(batch_size, self.window_size, -1)  # (B, ws, 12)

        branch_outs = []
        for i, branch in enumerate(self.branches):
            g = x_2d[:, :, self.group_cols[i]]           # (B, ws, 3)
            g_flat = g.reshape(batch_size, -1)            # (B, ws*3)
            feat = branch(g_flat)                         # (B, 48)
            branch_outs.append(feat)

        merged = torch.cat(branch_outs, dim=-1)           # (B, 192)
        out = self.merger(merged)                          # (B, ws*2)
        return out.view(batch_size, self.window_size, 2)
