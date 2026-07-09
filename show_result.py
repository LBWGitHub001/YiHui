#!/usr/bin/env python3
"""训练结果可视化: 加载模型, 对测试集生成逐文件预测 vs 真值对比图"""

import argparse
import os
import sys

# 在导入 config 之前解析 --config 参数
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--config', type=str, default=None,
                     help='指定 YAML 配置文件路径 (默认: config.yaml)')
_args, _ = _parser.parse_known_args()
if _args.config is not None:
    os.environ['YH_CONFIG_PATH'] = _args.config

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import (DATA_DIR, DATA_SUBDIR, LABEL_SUBDIR,
                    DATA_FILE_PATTERN, LABEL_FILE_PATTERN,
                    CSV_DELIMITER, CSV_SKIPROWS,
                    WINDOW_SIZE, STRIDE, MODEL_PATH, RESULT_DIR,
                    INFERENCE_BATCH_SIZE, NUM_WORKERS)
from model import MultiBranchMLP
from dataset import (KnockDataset, interval_vote, compute_global_stats,
                     get_all_ids, GROUP_INDICES)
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
    values = raw[:, 1:].astype(np.float32)  # (N, 12)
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
                      global_means=g_means, global_stds=g_stds)
    loader = DataLoader(ds, batch_size=INFERENCE_BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS)

    all_probs = []
    all_logits_list = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            pred = model(x)
            all_logits_list.append(pred.cpu().numpy())
            probs = torch.softmax(pred, dim=-1)
            all_probs.append(probs.cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_logits_raw = np.concatenate(all_logits_list, axis=0)

    point_prob = np.zeros((n_points, 2), dtype=np.float64)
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
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True,
                             gridspec_kw={'height_ratios': [2, 2, 1.5, 1.5]})
    x = np.arange(n_points)
    colors_accel = ['#38bdf8', '#f472b6', '#34d399']

    ax1 = axes[0]
    accel_cols = [0, 1, 2]
    labels_axis = ['X', 'Y', 'Z']
    for ci, (col, lbl, clr) in enumerate(zip(accel_cols, labels_axis, colors_accel)):
        ax1.plot(x, values[:, col], color=clr, linewidth=0.8, alpha=0.9,
                 label=f'{lbl}-accel')
    for start, end, status in seg_labels:
        if status == 1:
            ax1.axvspan(start - 1, end - 1, alpha=0.12, color='#ef4444')
    ax1.set_ylabel('Acceleration Amp (g)', fontsize=10)
    ax1.legend(loc='upper right', fontsize=8, ncol=3)
    ax1.set_title(f'File {fid} — Acceleration & Ground Truth Labels',
                  fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.2)
    ax1.set_xlim(0, n_points)

    ax2 = axes[1]
    vel_cols = [3, 4, 5]
    for ci, (col, lbl, clr) in enumerate(zip(vel_cols, labels_axis, colors_accel)):
        ax2.plot(x, values[:, col], color=clr, linewidth=0.8, alpha=0.9,
                 label=f'{lbl}-vel')
    for start, end, status in seg_labels:
        if status == 1:
            ax2.axvspan(start - 1, end - 1, alpha=0.12, color='#ef4444')
    ax2.set_ylabel('Velocity Amp (mm/s)', fontsize=10)
    ax2.legend(loc='upper right', fontsize=8, ncol=3)
    ax2.grid(True, alpha=0.2)
    ax2.set_xlim(0, n_points)

    ax3 = axes[2]
    ax3.fill_between(x, 0, point_prob[:, 1], alpha=0.4, color='#fbbf24',
                     label='P(knock=1)')
    ax3.plot(x, point_prob[:, 1], color='#f59e0b', linewidth=1.0)
    ax3.set_ylabel('Prob(knock)', fontsize=10)
    ax3.set_ylim(-0.05, 1.05)
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(True, alpha=0.2)

    errors = point_pred != point_labels
    ax3_twin = ax3.twinx()
    ax3_twin.fill_between(x, 0, errors.astype(float), alpha=0.25,
                          color='#ef4444', label='Prediction error', step='mid')
    ax3_twin.set_ylabel('Error', fontsize=10, color='#ef4444')
    ax3_twin.set_ylim(0, 2)
    ax3_twin.legend(loc='upper left', fontsize=8)
    ax3_twin.tick_params(axis='y', labelcolor='#ef4444')

    ax4 = axes[3]
    ax4.fill_between(x, 0.2, 0.8, where=point_labels == 1, alpha=0.7,
                     color='#22c55e', label='Ground Truth', step='mid')
    ax4.fill_between(x, 1.2, 1.8, where=point_pred == 1, alpha=0.7,
                     color='#38bdf8', label='Prediction', step='mid')
    ax4.set_ylim(0, 2)
    ax4.set_yticks([0.5, 1.5])
    ax4.set_yticklabels(['GT', 'Pred'])
    ax4.set_xlabel('Time Step', fontsize=11)
    ax4.legend(loc='upper right', fontsize=8)
    ax4.grid(True, alpha=0.2, axis='x')
    ax4.set_xlim(0, n_points)

    correct_votes = sum(1 for _, _, gt, voted in intervals if gt == voted)
    total_votes = len(intervals)
    point_acc = (point_pred == point_labels).mean()

    fig.text(0.02, 0.01,
             f'Point Accuracy: {point_acc:.2%}  |  '
             f'Interval Vote: {correct_votes}/{total_votes} '
             f'({correct_votes / total_votes:.1%})'
             if total_votes > 0 else '',
             fontsize=10, color='#64748b', family='monospace')

    plt.tight_layout(rect=[0, 0.03, 1, 1])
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
