#!/usr/bin/env python3
"""训练结果可视化: 加载模型, 对测试集生成逐文件预测 vs 真值对比图"""

import argparse
import os
import sys
import yaml
from pathlib import Path

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--config', type=str, default=None,
                     help='指定 YAML 配置文件路径 (默认: config.yaml)')
_args, _ = _parser.parse_known_args()
if _args.config is not None:
    os.environ['YH_CONFIG_PATH'] = _args.config

_CFG = yaml.safe_load(open(Path(os.environ.get('YH_CONFIG_PATH',
                         Path(__file__).parent / 'config.yaml'))))

_p = _CFG['paths']
DATA_DIR = str(_p['data_dir'])
DATA_SUBDIR = str(_p['data_subdir'])
LABEL_SUBDIR = str(_p['label_subdir'])
DATA_FILE_PATTERN = str(_p['data_file_pattern'])
LABEL_FILE_PATTERN = str(_p['label_file_pattern'])
MODEL_PATH = str(_p['model_path'])
RESULT_DIR = Path(_p['result_dir'])

_c = _CFG['csv']
CSV_DELIMITER = str(_c['delimiter'])
CSV_SKIPROWS = int(_c['skiprows'])

_w = _CFG['window']
WINDOW_SIZE = int(_w['size'])
STRIDE = int(_w['stride'])

_d = _CFG['data']
GROUP_NAMES = list(_d['group_names'])
GROUP_INDICES = [list(gi) for gi in _d['group_indices']]

_i = _CFG['inference']
INFERENCE_BATCH_SIZE = int(_i['batch_size'])

_t = _CFG['training']
NUM_WORKERS = int(_t['num_workers'])

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
from torch.utils.data import DataLoader

from model import MultiBranchMLP
from dataset import (KnockDataset, interval_vote, compute_global_stats,
                     get_all_ids)
from train import split_ids

# 中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_model(device='cpu'):
    model = MultiBranchMLP(window_size=WINDOW_SIZE).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device,
                                     weights_only=True))
    model.eval()
    return model


def plot_single_file(fid, model, device, save_dir, g_means, g_stds):
    """为单个测试文件生成预测可视化"""
    csv_path = os.path.join(DATA_DIR, DATA_SUBDIR,
                            DATA_FILE_PATTERN.format(fid=fid))
    raw = np.loadtxt(csv_path, delimiter=CSV_DELIMITER, skiprows=CSV_SKIPROWS)
    values = raw.astype(np.float32)  # (N, features)
    n_points = len(values)

    label_path = os.path.join(DATA_DIR, LABEL_SUBDIR,
                              LABEL_FILE_PATTERN.format(fid=fid))
    seg_labels = np.loadtxt(label_path, delimiter=CSV_DELIMITER,
                            skiprows=CSV_SKIPROWS, dtype=np.int32)
    if seg_labels.ndim == 1:
        seg_labels = seg_labels.reshape(1, -1)

    point_labels = np.zeros(n_points, dtype=np.int64)
    for start, end, status in seg_labels:
        point_labels[start - 1:end] = int(status)

    ds = KnockDataset(DATA_DIR, [fid], WINDOW_SIZE, STRIDE,
                      global_means=g_means, global_stds=g_stds,
                      full_coverage=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    all_probs = []
    all_logits_list = []
    with torch.no_grad():
        h = None
        for x, _ in loader:
            x = x.to(device)
            logits_1, logits_2, h = model.forward_stateful(x, h)
            probs = model.forward(x)
            all_probs.append(probs.cpu().numpy())
            logit_knock = logits_1[..., 1:2] - logits_1[..., 0:1]
            logit_vibration = logits_2[..., 1:2] - logits_2[..., 0:1]
            logit_normal = np.zeros_like(logit_knock.cpu().numpy())
            logits_3 = np.concatenate([logit_normal,
                                        logit_knock.cpu().numpy(),
                                        logit_vibration.cpu().numpy()], axis=-1)
            all_logits_list.append(logits_3)

    all_probs = np.concatenate(all_probs, axis=0)
    all_logits_raw = np.concatenate(all_logits_list, axis=0)

    num_classes = all_probs.shape[-1]
    point_prob = np.zeros((n_points, num_classes), dtype=np.float64)
    point_cnt = np.zeros(n_points, dtype=np.float64)
    num_windows = all_probs.shape[0]
    for i in range(num_windows):
        s = i * STRIDE
        e = min(s + WINDOW_SIZE, n_points)
        length = e - s
        point_prob[s:e] += all_probs[i, :length]
        point_cnt[s:e] += 1

    point_prob /= np.maximum(point_cnt[:, None], 1)
    point_pred = point_prob.argmax(axis=1)

    logits_tensor = torch.from_numpy(all_logits_raw).float()
    vote_results = interval_vote(logits_tensor, [fid], DATA_DIR,
                                 WINDOW_SIZE, STRIDE)
    intervals = vote_results.get(fid, [])

    # ---- 绘图 ----
    # predict panel shows probability of non-normal classes
    point_prob_anomaly = 1.0 - point_prob[:, 0] if num_classes > 2 else point_prob[:, 1]
    fig, axes = plt.subplots(3, 2, figsize=(20, 16),
                             gridspec_kw={'height_ratios': [1.2, 1.2, 1]})
    x = np.arange(n_points)
    colors_xyz = ['#38bdf8', '#f472b6', '#34d399']
    axis_label_map = {3: ['X', 'Y', 'Z'], 2: ['X', 'Z']}

    feature_panels = [
        (GROUP_INDICES[0], 'Acceleration Amplitude', 'Accel Amp (g)',    (0, 0)),
        (GROUP_INDICES[1], 'Velocity Amplitude',     'Vel Amp (mm/s)',   (0, 1)),
        (GROUP_INDICES[2], 'Pulse Coefficient',      'Pulse Coeff',      (1, 0)),
        (GROUP_INDICES[3], 'Velocity RMS',           'Vel RMS (mm/s)',   (1, 1)),
    ]

    for cols, title, ylabel, (row, col) in feature_panels:
        ax = axes[row, col]
        axis_labels = axis_label_map.get(len(cols), ['X', 'Y', 'Z'])
        for ci, cidx in enumerate(cols):
            clr = colors_xyz[ci % len(colors_xyz)]
            lbl = axis_labels[ci % len(axis_labels)]
            ax.plot(x, values[:, cidx], color=clr, linewidth=0.7, alpha=0.9,
                    label=f'{lbl}')
        # 标注敲击区域
        for start, end, status in seg_labels:
            if status != 0:
                ax.axvspan(start - 1, end - 1, alpha=0.12, color='#ef4444')
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(loc='upper right', fontsize=7, ncol=3)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.2)
        ax.set_xlim(0, n_points)
        ax.tick_params(labelsize=8)

    # 共享 x 轴标签
    for col in [0, 1]:
        axes[2, col].set_xlabel('Time Step', fontsize=10)

    # ---- 预测概率 + 错误 ----
    ax_prob = axes[2, 0]
    ax_prob.fill_between(x, 0, point_prob_anomaly, alpha=0.35, color='#fbbf24',
                         label='P(knock)')
    ax_prob.plot(x, point_prob_anomaly, color='#f59e0b', linewidth=0.8)
    ax_prob.set_ylabel('Prob(knock)', fontsize=10)
    ax_prob.set_ylim(-0.05, 1.05)
    ax_prob.legend(loc='upper right', fontsize=7)
    ax_prob.grid(True, alpha=0.2)
    ax_prob.set_title('Prediction Probability', fontsize=11, fontweight='bold')
    ax_prob.set_xlim(0, n_points)
    ax_prob.tick_params(labelsize=8)

    errors = point_pred != point_labels
    ax_err = ax_prob.twinx()
    ax_err.fill_between(x, 0, errors.astype(float), alpha=0.2,
                        color='#ef4444', label='Error', step='mid')
    ax_err.set_ylabel('Error', fontsize=10, color='#ef4444')
    ax_err.set_ylim(0, 2)
    ax_err.legend(loc='upper left', fontsize=7)
    ax_err.tick_params(axis='y', labelcolor='#ef4444', labelsize=8)

    # ---- 预测 vs 真值 ----
    ax_gt = axes[2, 1]
    ax_gt.fill_between(x, 0.2, 0.8, where=point_labels != 0, alpha=0.7,
                       color='#22c55e', label='Ground Truth', step='mid')
    ax_gt.fill_between(x, 1.2, 1.8, where=point_pred != 0, alpha=0.7,
                       color='#38bdf8', label='Prediction', step='mid')
    ax_gt.set_ylim(0, 2)
    ax_gt.set_yticks([0.5, 1.5])
    ax_gt.set_yticklabels(['GT', 'Pred'])
    ax_gt.legend(loc='upper right', fontsize=7)
    ax_gt.grid(True, alpha=0.2, axis='x')
    ax_gt.set_title('Prediction vs Ground Truth', fontsize=11, fontweight='bold')
    ax_gt.set_xlim(0, n_points)
    ax_gt.tick_params(labelsize=8)

    # 文件标题
    fig.suptitle(f'File {fid}', fontsize=15, fontweight='bold', y=0.99)

    correct_votes = sum(1 for _, _, gt, voted in intervals if gt == voted)
    total_votes = len(intervals)
    point_acc = (point_pred == point_labels).mean()

    fig.text(0.01, 0.005,
             f'Point Accuracy: {point_acc:.2%}  |  '
             f'Interval Vote: {correct_votes}/{total_votes} '
             f'({correct_votes / total_votes:.1%})'
             if total_votes > 0 else '',
             fontsize=10, color='#64748b', family='monospace')

    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    save_path = save_dir / f'{fid}_result.png'
    fig.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    return {
        'fid': fid,
        'n_points': n_points,
        'point_acc': point_acc,
        'total_intervals': total_votes,
        'correct_intervals': correct_votes,
        'interval_acc': correct_votes / total_votes if total_votes > 0 else 0,
        'save_path': str(save_path)
    }


def plot_summary(results, save_dir):
    """汇总所有测试文件的指标"""
    fids = [r['fid'] for r in results]
    point_accs = [r['point_acc'] for r in results]
    interval_accs = [r['interval_acc'] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = ['#22c55e' if a > 0.8 else '#fbbf24' if a > 0.6 else '#ef4444'
              for a in point_accs]
    axes[0].bar(range(len(fids)), point_accs, color=colors,
                edgecolor='white', linewidth=0.5)
    axes[0].axhline(y=np.mean(point_accs), color='#38bdf8', linestyle='--',
                    linewidth=1.5, label=f'Mean: {np.mean(point_accs):.3f}')
    axes[0].set_xticks(range(len(fids)))
    axes[0].set_xticklabels(fids)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel('Point Accuracy', fontsize=11)
    axes[0].set_xlabel('File ID', fontsize=11)
    axes[0].set_title('Per-File Point Accuracy', fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.2, axis='y')

    colors2 = ['#22c55e' if a > 0.8 else '#fbbf24' if a > 0.6 else '#ef4444'
               for a in interval_accs]
    axes[1].bar(range(len(fids)), interval_accs, color=colors2,
                edgecolor='white', linewidth=0.5)
    axes[1].axhline(y=np.mean(interval_accs), color='#38bdf8', linestyle='--',
                    linewidth=1.5, label=f'Mean: {np.mean(interval_accs):.3f}')
    axes[1].set_xticks(range(len(fids)))
    axes[1].set_xticklabels(fids)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel('Interval Vote Accuracy', fontsize=11)
    axes[1].set_xlabel('File ID', fontsize=11)
    axes[1].set_title('Per-File Interval Vote Accuracy',
                      fontsize=13, fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.2, axis='y')

    plt.tight_layout()
    fig.savefig(save_dir / 'summary.png', dpi=120, bbox_inches='tight',
                facecolor='white')
    plt.close(fig)

    print(f"\n{'='*65}")
    print(f"{'File':<8} {'Points':<8} {'Point Acc':<12} "
          f"{'Interval':<16} {'Vote Acc'}")
    print(f"{'-'*65}")
    for r in results:
        print(f"{r['fid']:<8} {r['n_points']:<8} "
              f"{r['point_acc']:<12.2%} "
              f"{r['correct_intervals']}/{r['total_intervals']:<12} "
              f"{r['interval_acc']:.2%}")
    print(f"{'-'*65}")
    mean_pa = np.mean([r['point_acc'] for r in results])
    mean_ia = np.mean([r['interval_acc'] for r in results])
    total_correct = sum(r['correct_intervals'] for r in results)
    total_int = sum(r['total_intervals'] for r in results)
    print(f"{'MEAN':<8} {'':<8} {mean_pa:<12.2%} "
          f"{total_correct}/{total_int:<12} {mean_ia:.2%}")
    print(f"{'='*65}\n")
    print(f'Plots saved to: {save_dir.resolve()}/')


def main():
    parser = argparse.ArgumentParser(parents=[_parser])
    parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Config: {os.environ.get("YH_CONFIG_PATH", "config.yaml")}')
    print(f'Device: {device}')

    if not os.path.exists(MODEL_PATH):
        print(f'Error: {MODEL_PATH} not found. Run train.py first.')
        sys.exit(1)

    print('Loading model...')
    model = load_model(device)

    test_ids = get_all_ids()
    print(f'Files to visualize: {len(test_ids)} (all)')

    _, _, train_ids_for_stat = split_ids(test_ids)
    g_means, g_stds = compute_global_stats(DATA_DIR, train_ids_for_stat)
    g_means, g_stds = compute_global_stats(DATA_DIR, test_ids)

    save_dir = RESULT_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for fid in test_ids:
        print(f'  Processing file {fid}...')
        r = plot_single_file(fid, model, device, save_dir, g_means, g_stds)
        results.append(r)

    results.sort(key=lambda x: x['fid'])
    plot_summary(results, save_dir)


if __name__ == '__main__':
    main()
