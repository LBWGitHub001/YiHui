import os
import numpy as np
import torch
from torch.utils.data import Dataset

# 12列特征(去掉序号后)分为4组, 每组3个轴(X/Y/Z)
# [0:3] 加速度幅值, [3:6] 速度幅值,
# [6,8,10] 脉冲系数, [7,9,11] 速度RMS
GROUP_NAMES = ['accel', 'vel', 'pulse_coeff', 'vel_rms']
GROUP_INDICES = [[0, 1, 2], [3, 4, 5], [6, 8, 10], [7, 9, 11]]
NUM_GROUPS = len(GROUP_INDICES)
FEAT_PER_GROUP = 3  # X, Y, Z 各一


def compute_global_stats(data_dir, file_ids):
    """计算每组特征各自的全局均值/标准差 (4组 × 3特征)"""
    collectors = [[] for _ in range(NUM_GROUPS)]
    for fid in file_ids:
        csv_path = os.path.join(data_dir, 'data', f'{fid}_selected.csv')
        data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
        values = data[:, 1:].astype(np.float32)
        for g in range(NUM_GROUPS):
            collectors[g].append(values[:, GROUP_INDICES[g]])

    means, stds = [], []
    for g in range(NUM_GROUPS):
        merged = np.concatenate(collectors[g], axis=0)
        means.append(merged.mean(axis=0, keepdims=True))
        s = merged.std(axis=0, keepdims=True)
        s = np.where(s == 0, 1.0, s)
        stds.append(s)
    return means, stds


class KnockDataset(Dataset):
    def __init__(self, data_dir, file_ids, window_size=32, stride=10,
                 global_means=None, global_stds=None):
        self.samples = []
        self.labels = []

        for fid in file_ids:
            csv_path = os.path.join(data_dir, 'data', f'{fid}_selected.csv')
            label_path = os.path.join(data_dir, 'labels', f'{fid}_clean.txt')

            data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
            values = data[:, 1:].astype(np.float32)  # 去掉序号列

            # 分组归一化: 4组各自用各自的 mean/std
            for g in range(NUM_GROUPS):
                g_cols = GROUP_INDICES[g]
                g_mean = (global_means[g] if global_means is not None
                          else values[:, g_cols].mean(axis=0, keepdims=True))
                g_std = (global_stds[g] if global_stds is not None
                         else values[:, g_cols].std(axis=0, keepdims=True))
                g_std = np.where(g_std == 0, 1.0, g_std)
                values[:, g_cols] = (values[:, g_cols] - g_mean) / g_std

            seg_labels = np.loadtxt(label_path, delimiter=',', skiprows=1,
                                    dtype=np.int32)
            if seg_labels.ndim == 1:
                seg_labels = seg_labels.reshape(1, -1)

            n = len(values)
            point_labels = np.zeros(n, dtype=np.int64)
            for start, end, status in seg_labels:
                s = start - 1
                e = min(end, n)
                point_labels[s:e] = int(status)

            for i in range(0, n - window_size + 1, stride):
                window = values[i:i + window_size]
                label_seg = point_labels[i:i + window_size]
                self.samples.append(window.flatten().astype(np.float32))
                self.labels.append(label_seg)

        self.samples = np.array(self.samples, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.samples[idx]),
                torch.from_numpy(self.labels[idx]))

    @property
    def total_features(self):
        return sum(len(gi) for gi in GROUP_INDICES)  # 12

    @property
    def group_feat_size(self):
        """每个分支的输入维度: window_size × FEAT_PER_GROUP"""
        return None  # 需要在知道 window_size 时计算


def interval_vote(predictions, file_ids, data_dir, window_size=32, stride=10):
    """区间投票: 逐窗口逐点预测聚合后, 在每个标注区间上投票"""
    results = {}
    pred_idx = 0

    for fid in file_ids:
        csv_path = os.path.join(data_dir, 'data', f'{fid}_selected.csv')
        label_path = os.path.join(data_dir, 'labels', f'{fid}_clean.txt')

        data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
        n = len(data)

        seg_labels = np.loadtxt(label_path, delimiter=',', skiprows=1,
                                dtype=np.int32)
        if seg_labels.ndim == 1:
            seg_labels = seg_labels.reshape(1, -1)

        num_windows = (n - window_size) // stride + 1
        file_preds = predictions[pred_idx:pred_idx + num_windows]
        if hasattr(file_preds, 'numpy'):
            file_preds = file_preds.numpy()
        pred_idx += num_windows

        acc = np.zeros(n, dtype=np.float64)
        cnt = np.zeros(n, dtype=np.float64)
        for i in range(num_windows):
            s = i * stride
            e = min(s + window_size, n)
            length = e - s
            probs = 1.0 / (1.0 + np.exp(-file_preds[i, :length, 1]))
            acc[s:e] += probs
            cnt[s:e] += 1

        point_probs = acc / np.maximum(cnt, 1)

        file_results = []
        for start, end, status in seg_labels:
            s, e = start - 1, end
            if e > s:
                voted = point_probs[s:e].mean() >= 0.5
            else:
                voted = False
            file_results.append((start, end, int(status), int(voted)))

        results[fid] = file_results

    return results
