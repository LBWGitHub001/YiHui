#!/usr/bin/env python3
"""
超参数随机搜索脚本
对 config.yaml 中定义的超参数空间进行随机搜索，
每次试验训练模型并在验证集上评估 interval vote 准确率。
搜索结束后自动将最优参数写入 config.yaml。

用法:
  python tune.py                  # 默认 50 次试验
  python tune.py --trials 100     # 100 次试验
  python tune.py --quick          # 快速模式: 20 次试验, 30 epoch
  python tune.py --config my.yaml # 使用自定义配置文件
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

import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import KnockDataset, interval_vote, compute_global_stats, get_all_ids
from model import MultiBranchMLP, multi_task_loss
from loss import ce_loss

# ============================================================
# 搜索空间定义 — 每个超参数的候选范围
# 使用随机搜索: 每次从范围内均匀/对数均匀采样一个值
# ============================================================
SEARCH_SPACE = {
    'window': {
        'size':     {'type': 'choice',   'values': [16, 24, 32, 48, 64]},
        'stride':   {'type': 'choice',   'values': [5, 8, 10, 16]},
    },
    'model': {
        'branch_hidden': {'type': 'choice', 'values': [
            [32, 16], [48, 32], [64, 48], [96, 64], [128, 64]
        ]},
        'merge_hidden':  {'type': 'choice', 'values': [
            [64, 32], [128, 64], [192, 96], [256, 128]
        ]},
        'dropout':       {'type': 'uniform', 'low': 0.0, 'high': 0.6},
    },
    'training': {
        'learning_rate':      {'type': 'log_uniform', 'low': 5e-5, 'high': 5e-3},
        'weight_decay':       {'type': 'log_uniform', 'low': 1e-6, 'high': 1e-2},
        'batch_size':         {'type': 'choice',      'values': [32, 64, 128]},
        'early_stop_patience': {'type': 'choice',      'values': [8, 10, 15]},
    },
    'inference': {
        'vote_threshold':      {'type': 'uniform', 'low': 0.3, 'high': 0.7},
    },
}

# 未纳入搜索的固定参数 (从 config.yaml 读取)
FIXED_CONFIG = None
CFG_PATH = Path(__file__).parent / 'config.yaml'


def load_config():
    with open(CFG_PATH, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_config(cfg, path=None):
    path = path or CFG_PATH
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)


def sample_param(param_def):
    """根据搜索空间定义采样一个参数值"""
    t = param_def['type']
    if t == 'choice':
        return random.choice(param_def['values'])
    elif t == 'uniform':
        return random.uniform(param_def['low'], param_def['high'])
    elif t == 'log_uniform':
        lo = np.log(param_def['low'])
        hi = np.log(param_def['high'])
        return float(np.exp(random.uniform(lo, hi)))
    else:
        raise ValueError(f'Unknown param type: {t}')


def sample_config(base_cfg):
    """从 base config + 搜索空间采样生成一个新的 trial config"""
    import copy
    cfg = copy.deepcopy(base_cfg)

    for section, params in SEARCH_SPACE.items():
        for key, pdef in params.items():
            val = sample_param(pdef)
            if isinstance(val, (np.floating,)):
                val = float(val)
            elif isinstance(val, (np.integer,)):
                val = int(val)
            cfg.setdefault(section, {})[key] = val

    return cfg


def validate_stride_lt_window(cfg):
    """确保 stride <= window_size，否则无效"""
    ws = cfg['window']['size']
    st = cfg['window']['stride']
    return st <= ws


def train_and_eval(cfg, data_dir, device, quick=False):
    """用给定配置训练模型，返回验证集 interval vote 准确率"""
    seed = cfg['training']['seed']

    window_size = cfg['window']['size']
    stride = cfg['window']['stride']
    batch_size = cfg['training']['batch_size']
    epochs = 30 if quick else cfg['training']['epochs']
    lr = cfg['training']['learning_rate']
    weight_decay = cfg['training']['weight_decay']
    patience = cfg['training']['early_stop_patience']
    branch_hidden = tuple(cfg['model']['branch_hidden'])
    merge_hidden = tuple(cfg['model']['merge_hidden'])
    dropout = cfg['model']['dropout']
    vote_threshold = cfg['inference']['vote_threshold']

    all_ids = get_all_ids(data_dir)

    from train import split_ids
    train_ids, val_ids, _ = split_ids(all_ids,
                                       train_r=cfg['training']['train_ratio'],
                                       val_r=cfg['training']['val_ratio'],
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

    model = MultiBranchMLP(window_size=window_size,
                           branch_hidden=branch_hidden,
                           merge_hidden=merge_hidden,
                           dropout=dropout).to(device)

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

    # 区间投票评估 (验证集)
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

    # 临时覆盖阈值
    import dataset as ds_mod
    original_threshold = ds_mod.VOTE_THRESHOLD
    ds_mod.VOTE_THRESHOLD = vote_threshold

    results = interval_vote(all_preds, val_ids, data_dir, window_size, stride)

    ds_mod.VOTE_THRESHOLD = original_threshold

    total = 0
    correct = 0
    for fid, intervals in results.items():
        for _, _, gt, voted in intervals:
            total += 1
            if gt == voted:
                correct += 1

    vote_acc = correct / total if total > 0 else 0.0

    # 点级验证准确率
    val_correct = 0
    val_total = 0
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


def main():
    parser = argparse.ArgumentParser(
        description='Hyperparameter search for knock detection model',
        parents=[_parser],
    )
    parser.add_argument('--trials', type=int, default=50,
                        help='Number of search trials (default: 50)')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: fewer epochs (30) and trials (20)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Search random seed')
    args = parser.parse_args()

    if args.quick:
        args.trials = min(args.trials, 20)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Config: {os.environ.get("YH_CONFIG_PATH", "config.yaml")}')
    print(f'Device: {device}')
    print(f'Trials: {args.trials}')
    print(f'Quick mode: {args.quick}')

    base_cfg = load_config()
    data_dir = base_cfg['paths']['data_dir']

    log_dir = Path('tune_results')
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'search_{timestamp}.json'

    best_score = -1.0
    best_config = None
    history = []

    for trial in range(1, args.trials + 1):
        # 每次试验使用独立种子，确保采样多样性
        trial_seed = args.seed * 1000 + trial
        random.seed(trial_seed)
        np.random.seed(trial_seed)
        torch.manual_seed(trial_seed)

        # 生成配置，确保 stride <= window_size
        cfg = None
        for _ in range(100):  # 最多重试100次
            cfg = sample_config(base_cfg)
            if validate_stride_lt_window(cfg):
                break

        ws = cfg['window']['size']
        st = cfg['window']['stride']
        lr = cfg['training']['learning_rate']
        bs = cfg['training']['batch_size']
        dr = cfg['model']['dropout']
        vt = cfg['inference']['vote_threshold']
        bh = cfg['model']['branch_hidden']
        mh = cfg['model']['merge_hidden']

        print(f'\n=== Trial {trial}/{args.trials} ===')
        print(f'  ws={ws} st={st} lr={lr:.2e} bs={bs} dr={dr:.2f} vt={vt:.2f}')
        print(f'  branch={list(bh)} merge={list(mh)}')

        t0 = time.time()
        result = train_and_eval(cfg, data_dir, device, quick=args.quick)

        if result is None:
            print(f'  [SKIP] 训练失败')
            continue

        elapsed = time.time() - t0
        score = result['vote_acc']
        pa = result['point_acc']

        print(f'  Interval Vote Acc: {score:.4f} ({result["correct_intervals"]}/{result["total_intervals"]})')
        print(f'  Point Acc: {pa:.4f}  |  Time: {elapsed:.1f}s')

        record = {
            'trial': trial,
            'interval_vote_acc': score,
            'point_acc': pa,
            'config': cfg,
            'time_sec': round(elapsed, 1),
        }
        history.append(record)

        if score > best_score:
            best_score = score
            best_config = cfg
            print(f'  *** NEW BEST ***')

        # 增量保存
        with open(log_file, 'w') as f:
            json.dump({'best_score': best_score, 'best_config': best_config,
                        'trials': history}, f, indent=2, ensure_ascii=False,
                       default=str)

    # 输出最佳结果
    print(f'\n{"="*60}')
    print(f'Best Interval Vote Acc: {best_score:.4f}')
    print(f'Best config:')
    for section in ['window', 'model', 'training', 'inference']:
        if section in best_config:
            for k, v in best_config[section].items():
                print(f'  {section}.{k} = {v}')

    # 保存最佳配置到新的 yaml
    best_yaml = log_dir / f'best_config_{timestamp}.yaml'
    save_config(best_config, best_yaml)
    print(f'\nBest config saved to: {best_yaml}')

    # 更新当前 config.yaml
    save_config(best_config, CFG_PATH)
    print(f'Updated: {CFG_PATH}')


if __name__ == '__main__':
    main()
