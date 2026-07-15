import os
import yaml
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

_CFG = yaml.safe_load(open(Path(os.environ.get('YH_CONFIG_PATH',
                         Path(__file__).parent / 'config.yaml'))))

_p = _CFG['paths']
DATA_DIR = str(_p['data_dir'])
DATA_SUBDIR = str(_p['data_subdir'])
LABEL_SUBDIR = str(_p['label_subdir'])
DATA_FILE_PATTERN = str(_p['data_file_pattern'])
LABEL_FILE_PATTERN = str(_p['label_file_pattern'])

_c = _CFG['csv']
CSV_DELIMITER = str(_c['delimiter'])
CSV_SKIPROWS = int(_c['skiprows'])

_d = _CFG['data']
GROUP_NAMES = list(_d['group_names'])
GROUP_INDICES = [list(gi) for gi in _d['group_indices']]
NUM_GROUPS = len(GROUP_INDICES)

_w = _CFG['window']
WINDOW_SIZE = int(_w['size'])
STRIDE = int(_w['stride'])


def compute_global_stats(data_dir=DATA_DIR, file_ids=None):
    if file_ids is None:
        file_ids = get_all_ids(data_dir)
    collectors = [[] for _ in range(NUM_GROUPS)]
    for fid in file_ids:
        csv_path = os.path.join(data_dir, DATA_SUBDIR,
                                DATA_FILE_PATTERN.format(fid=fid))
        data = np.loadtxt(csv_path, delimiter=CSV_DELIMITER,
                          skiprows=CSV_SKIPROWS)
        values = data.astype(np.float32)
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


def get_all_ids(data_dir=DATA_DIR):
    return sorted(
        int(f.split('_')[0])
        for f in os.listdir(os.path.join(data_dir, DATA_SUBDIR))
        if f.endswith('_selected.csv')
    )


class KnockDataset(Dataset):
    def __init__(self, data_dir=DATA_DIR, file_ids=None, window_size=WINDOW_SIZE,
                 stride=STRIDE, global_means=None, global_stds=None,
                 full_coverage=True):
        self.samples = []
        self.labels = []

        for fid in (file_ids or []):
            csv_path = os.path.join(data_dir, DATA_SUBDIR,
                                    DATA_FILE_PATTERN.format(fid=fid))
            label_path = os.path.join(data_dir, LABEL_SUBDIR,
                                      LABEL_FILE_PATTERN.format(fid=fid))

            data = np.loadtxt(csv_path, delimiter=CSV_DELIMITER,
                              skiprows=CSV_SKIPROWS)
            values = data.astype(np.float32)

            for g in range(NUM_GROUPS):
                g_cols = GROUP_INDICES[g]
                g_mean = (global_means[g] if global_means is not None
                          else values[:, g_cols].mean(axis=0, keepdims=True))
                g_std = (global_stds[g] if global_stds is not None
                         else values[:, g_cols].std(axis=0, keepdims=True))
                g_std = np.where(g_std == 0, 1.0, g_std)
                values[:, g_cols] = (values[:, g_cols] - g_mean) / g_std

            seg_labels = np.loadtxt(label_path, delimiter=CSV_DELIMITER,
                                    skiprows=CSV_SKIPROWS, dtype=np.int32)
            if seg_labels.ndim == 1:
                seg_labels = seg_labels.reshape(1, -1)

            n = len(values)
            point_labels = np.zeros(n, dtype=np.int64)
            for start, end, status in seg_labels:
                s = start - 1
                e = min(end, n)
                point_labels[s:e] = int(status)

            if full_coverage:
                for offset in range(stride):
                    for i in range(offset, n - window_size + 1, stride):
                        window = values[i:i + window_size]
                        label_seg = point_labels[i:i + window_size]
                        self.samples.append(window.flatten().astype(np.float32))
                        self.labels.append(label_seg)
            else:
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
        return sum(len(gi) for gi in GROUP_INDICES)


def interval_vote(predictions, file_ids, data_dir=DATA_DIR,
                  window_size=WINDOW_SIZE, stride=STRIDE):
    results = {}
    pred_idx = 0

    for fid in file_ids:
        csv_path = os.path.join(data_dir, DATA_SUBDIR,
                                DATA_FILE_PATTERN.format(fid=fid))
        label_path = os.path.join(data_dir, LABEL_SUBDIR,
                                  LABEL_FILE_PATTERN.format(fid=fid))

        data = np.loadtxt(csv_path, delimiter=CSV_DELIMITER,
                          skiprows=CSV_SKIPROWS)
        n = len(data)

        seg_labels = np.loadtxt(label_path, delimiter=CSV_DELIMITER,
                                skiprows=CSV_SKIPROWS, dtype=np.int32)
        if seg_labels.ndim == 1:
            seg_labels = seg_labels.reshape(1, -1)

        num_windows = (n - window_size) // stride + 1
        file_preds = predictions[pred_idx:pred_idx + num_windows]
        if hasattr(file_preds, 'numpy'):
            file_preds = file_preds.numpy()
        pred_idx += num_windows

        cnt = np.zeros(n, dtype=np.float64)
        num_classes = file_preds.shape[-1]
        point_probs_all = np.zeros((n, num_classes), dtype=np.float64)
        for i in range(num_windows):
            s = i * stride
            e = min(s + window_size, n)
            length = e - s
            logits = file_preds[i, :length]
            exps = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = exps / exps.sum(axis=-1, keepdims=True)
            cnt[s:e] += 1
            point_probs_all[s:e] += probs

        for t in range(num_classes):
            point_probs_all[:, t] /= np.maximum(cnt, 1)

        file_results = []
        for start, end, status in seg_labels:
            s, e = start - 1, end
            if e > s:
                avg_probs = point_probs_all[s:e].mean(axis=0)
                voted = int(np.argmax(avg_probs))
            else:
                voted = 0
            file_results.append((start, end, int(status), voted))

        results[fid] = file_results

    return results
