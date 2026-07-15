#!/usr/bin/env python3
"""
神经网络结构搜索 (Neural Architecture Search)
对 MultiBranchMLP 的层数、宽度、激活函数、归一化方式进行搜索。

搜索维度:
  1. 分支深度与宽度 — 每分支隐藏层层数 (1~4) 及每层神经元数
  2. 融合层深度与宽度 — 融合 MLP 隐藏层层数 (1~3) 及每层神经元数
  3. 激活函数 — ReLU / GELU / LeakyReLU / SiLU / ELU
  4. 归一化 — BatchNorm / LayerNorm / None
  5. 特征分组策略 — 4组 / 3组 / 2组 / 单分支

用法:
  python tune_arch.py                  # 默认 30 次结构搜索
  python tune_arch.py --trials 50      # 50 次
  python tune_arch.py --quick          # 快速模式: 15 次, 30 epoch
  python tune_arch.py --config my.yaml # 使用自定义配置文件
"""
import argparse
import os
import sys

# 在导入其他模块之前解析 --config 参数
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--config', type=str, default=None,
                     help='指定 YAML 配置文件路径 (默认: config.yaml)')
_args, _ = _parser.parse_known_args()
if _args.config is not None:
    os.environ['YH_CONFIG_PATH'] = _args.config

import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import (KnockDataset, interval_vote, compute_global_stats,
                     get_all_ids)
from model import MultiBranchMLP, multi_task_loss
from extractors import _ACTIVATIONS, _NORMALIZATIONS
from loss import ce_loss

CFG_PATH = Path(__file__).parent / 'config.yaml'

_CFG = yaml.safe_load(open(Path(os.environ.get('YH_CONFIG_PATH', CFG_PATH))))
GROUP_NAMES = list(_CFG['data']['group_names'])
GROUP_INDICES = [list(gi) for gi in _CFG['data']['group_indices']]

# ============================================================
# 结构搜索空间
# ============================================================

# 特征分组策略 — 将12个特征按不同方式分配到分支
# 原始 GROUP_INDICES: [[0,1,2],[3,4,5],[6,8,10],[7,9,11]]
FEATURE_GROUPINGS = {
    '4branch':  [[0, 1, 2], [3, 4, 5], [6, 8, 10], [7, 9, 11]],
    '3branch':  [[0, 1, 2, 6, 8, 10], [3, 4, 5], [7, 9, 11]],
    '2branch':  [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]],
    '1branch':  [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]],
}

# 分支层数 → 可选的每层宽度组合
# 格式: (depth, example_widths) — 具体宽度从候选池中随机组合
BRANCH_DEPTH_POOL = [1, 2, 3, 4]
BRANCH_WIDTH_POOL = [16, 24, 32, 48, 64, 96, 128, 192]

# 融合层层数 → 可选宽度
MERGE_DEPTH_POOL = [1, 2, 3]
MERGE_WIDTH_POOL = [32, 48, 64, 96, 128, 192, 256, 384, 512]

# 激活函数候选
ACTIVATION_POOL = list(_ACTIVATIONS.keys())

# 归一化候选
NORMALIZATION_POOL = list(_NORMALIZATIONS.keys())


def sample_branch_layers():
    """采样分支隐藏层配置: 返回递增或递减的宽度列表"""
    depth = random.choice(BRANCH_DEPTH_POOL)
    widths = sorted(random.sample(BRANCH_WIDTH_POOL, min(depth, len(BRANCH_WIDTH_POOL))))
    # 随机决定递增或递减
    if random.random() > 0.5:
        widths = widths[::-1]
    return widths


def sample_merge_layers():
    """采样融合层隐藏层配置"""
    depth = random.choice(MERGE_DEPTH_POOL)
    widths = sorted(random.sample(MERGE_WIDTH_POOL, min(depth, len(MERGE_WIDTH_POOL))))
    # 融合层通常用递减 (bottleneck)
    widths = widths[::-1]
    return widths


def load_config():
    with open(CFG_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_config(cfg, path=None):
    path = path or CFG_PATH
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)


def sample_arch_config(base_cfg):
    """生成一个随机网络结构配置，训练超参保持不变"""
    cfg = copy.deepcopy(base_cfg)

    # 采样结构参数
    branch_layers = sample_branch_layers()
    merge_layers = sample_merge_layers()
    activation = random.choice(ACTIVATION_POOL)
    normalization = random.choice(NORMALIZATION_POOL)
    grouping_name = random.choice(list(FEATURE_GROUPINGS.keys()))
    grouping = FEATURE_GROUPINGS[grouping_name]

    cfg['model']['branch_hidden'] = branch_layers
    cfg['model']['merge_hidden'] = merge_layers
    cfg['model']['activation'] = activation
    cfg['model']['normalization'] = normalization

    return cfg, {
        'branch_hidden': branch_layers,
        'merge_hidden': merge_layers,
        'activation': activation,
        'normalization': normalization,
        'grouping': grouping_name,
        'group_indices': grouping,
        'num_branches': len(grouping),
        'total_params': None,
    }


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_and_eval_arch(cfg, arch_info, data_dir, device, quick=False):
    """用给定结构训练模型，返回验证集 interval vote 准确率"""
    training = cfg['training']
    seed = training['seed']

    window_size = cfg['window']['size']
    stride = cfg['window']['stride']
    batch_size = training['batch_size']
    epochs = 30 if quick else training['epochs']
    lr = training['learning_rate']
    weight_decay = training['weight_decay']
    patience = training['early_stop_patience']
    dropout = cfg['model']['dropout']
    vote_threshold = cfg['inference']['vote_threshold']

    branch_hidden = tuple(arch_info['branch_hidden'])
    merge_hidden = tuple(arch_info['merge_hidden'])
    activation = arch_info['activation']
    normalization = arch_info['normalization']
    group_indices = arch_info['group_indices']

    all_ids = get_all_ids(data_dir)
    from train import split_ids
    train_ids, val_ids, _ = split_ids(all_ids,
                                       train_r=training['train_ratio'],
                                       val_r=training['val_ratio'],
                                       seed=seed)

    g_means, g_stds = compute_global_stats(data_dir, train_ids)

    train_ds = KnockDataset(data_dir, train_ids, window_size, stride,
                            global_means=g_means, global_stds=g_stds)
    val_ds = KnockDataset(data_dir, val_ids, window_size, stride,
                          global_means=g_means, global_stds=g_stds)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0)

    model = MultiBranchMLP(
        window_size=window_size,
        branch_hidden=branch_hidden,
        merge_hidden=merge_hidden,
        dropout=dropout,
        activation=activation,
        normalization=normalization,
        group_indices=group_indices
    ).to(device)

    arch_info['total_params'] = count_params(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_val_loss = float('inf')
    best_model_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits_1, logits_2 = model.forward_heads(x)
            loss = multi_task_loss(logits_1, logits_2, y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss += ce_loss(model.forward_logits(x), y).item()
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_model_state is None:
        return None

    model.load_state_dict(best_model_state)
    model.eval()

    # 区间投票评估
    all_preds = []
    with torch.no_grad():
        for fid in val_ids:
            ds = KnockDataset(data_dir, [fid], window_size, stride,
                              full_coverage=False)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                num_workers=0)
            for x, _ in loader:
                x = x.to(device)
                all_preds.append(model.forward_logits(x).cpu())

    all_preds = torch.cat(all_preds, dim=0)

    import dataset as ds_mod
    orig_thresh = ds_mod.VOTE_THRESHOLD
    ds_mod.VOTE_THRESHOLD = vote_threshold
    results = interval_vote(all_preds, val_ids, data_dir, window_size, stride)
    ds_mod.VOTE_THRESHOLD = orig_thresh

    total = correct = 0
    for fid, intervals in results.items():
        for _, _, gt, voted in intervals:
            total += 1
            if gt == voted:
                correct += 1
    vote_acc = correct / total if total > 0 else 0.0

    # 点级准确率
    val_correct = val_total = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            pred_cls = model(x).argmax(dim=-1)
            val_correct += (pred_cls == y).sum().item()
            val_total += y.numel()
    point_acc = val_correct / val_total if val_total > 0 else 0.0

    return {
        'vote_acc': vote_acc,
        'point_acc': point_acc,
        'total_intervals': total,
        'correct_intervals': correct,
    }


def format_layers(layers):
    return '→'.join(str(d) for d in layers)


def main():
    parser = argparse.ArgumentParser(
        description='Neural Architecture Search',
        parents=[_parser],
    )
    parser.add_argument('--trials', type=int, default=30,
                        help='Number of architecture trials (default: 30)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: fewer epochs and trials')
    parser.add_argument('--seed', type=int, default=123,
                        help='Search random seed')
    args = parser.parse_args()

    if args.quick:
        args.trials = min(args.trials, 15)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Config: {os.environ.get("YH_CONFIG_PATH", "config.yaml")}')
    print(f'Device: {device}')
    print(f'Architecture trials: {args.trials}')

    base_cfg = load_config()
    data_dir = base_cfg['paths']['data_dir']

    log_dir = Path('arch_results')
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'arch_{timestamp}.json'

    best_score = -1.0
    best_config = None
    best_arch = None
    history = []

    for trial in range(1, args.trials + 1):
        # 每次试验使用独立种子，确保采样多样性
        trial_seed = args.seed * 1000 + trial
        random.seed(trial_seed)
        np.random.seed(trial_seed)
        torch.manual_seed(trial_seed)

        cfg, arch_info = sample_arch_config(base_cfg)

        print(f'\n{"="*60}')
        print(f'Trial {trial}/{args.trials}')
        print(f'  Branches: {arch_info["num_branches"]} ({arch_info["grouping"]})')
        print(f'  Branch:   {format_layers(arch_info["branch_hidden"])}')
        print(f'  Merge:    {format_layers(arch_info["merge_hidden"])}')
        print(f'  Act: {arch_info["activation"]:<10}  Norm: {arch_info["normalization"]:<8}')
        print(f'  Group: {arch_info["group_indices"]}')

        t0 = time.time()
        result = train_and_eval_arch(cfg, arch_info, data_dir, device,
                                     quick=args.quick)

        if result is None:
            print(f'  [SKIP] 训练失败')
            continue

        elapsed = time.time() - t0
        score = result['vote_acc']
        params = arch_info['total_params']
        arch_info['total_params'] = params  # update after training

        print(f'  Params: {params:,}  |  Time: {elapsed:.0f}s')
        print(f'  Vote Acc: {score:.4f} ({result["correct_intervals"]}/{result["total_intervals"]})')
        print(f'  Point Acc: {result["point_acc"]:.4f}')

        record = {
            'trial': trial,
            'interval_vote_acc': score,
            'point_acc': result['point_acc'],
            'architecture': arch_info,
            'time_sec': round(elapsed, 1),
        }
        history.append(record)

        if score > best_score:
            best_score = score
            best_config = cfg
            best_arch = arch_info
            print(f'  *** NEW BEST ***')

        # 增量保存
        with open(log_file, 'w') as f:
            json.dump({'best_score': best_score, 'best_architecture': best_arch,
                        'trials': history}, f, indent=2, ensure_ascii=False,
                       default=str)

    # ============================================================
    # 输出最佳结果
    # ============================================================
    print(f'\n{"="*60}')
    print(f'Best Interval Vote Acc: {best_score:.4f}')

    if best_arch:
        print(f'\nBest architecture:')
        print(f'  Branches:  {best_arch["num_branches"]} ({best_arch["grouping"]})')
        print(f'  Branch:    {format_layers(best_arch["branch_hidden"])}')
        print(f'  Merge:     {format_layers(best_arch["merge_hidden"])}')
        print(f'  Activation: {best_arch["activation"]}')
        print(f'  Norm:       {best_arch["normalization"]}')
        print(f'  Params:     {best_arch["total_params"]:,}')
        print(f'  Groups:     {best_arch["group_indices"]}')

    # 保存最佳配置
    if best_config:
        best_yaml = log_dir / f'best_arch_{timestamp}.yaml'
        save_config(best_config, best_yaml)
        print(f'\nBest architecture config saved to: {best_yaml}')

        # 更新当前 config.yaml
        save_config(best_config, CFG_PATH)
        print(f'Updated: {CFG_PATH}')

    # 打印搜索统计
    if history:
        acts = {}
        norms = {}
        groups = {}
        for h in history:
            a = h['architecture']
            acts[a['activation']] = acts.get(a['activation'], 0) + 1
            norms[a['normalization']] = norms.get(a['normalization'], 0) + 1
            groups[a['grouping']] = groups.get(a['grouping'], 0) + 1

        print(f'\nSearch statistics ({len(history)} completed trials):')
        print(f'  Activations:    {acts}')
        print(f'  Normalizations: {norms}')
        print(f'  Groupings:      {groups}')

        top5 = sorted(history, key=lambda x: -x['interval_vote_acc'])[:5]
        print(f'\nTop 5 architectures:')
        for i, h in enumerate(top5):
            a = h['architecture']
            print(f'  {i+1}. vote_acc={h["interval_vote_acc"]:.4f}  '
                  f'branch={format_layers(a["branch_hidden"])}  '
                  f'merge={format_layers(a["merge_hidden"])}  '
                  f'act={a["activation"]} norm={a["normalization"]} '
                  f'grp={a["grouping"]} params={a["total_params"]:,}')


if __name__ == '__main__':
    main()
