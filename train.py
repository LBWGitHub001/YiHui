import argparse
import os
import sys

# 在导入 config 之前解析 --config 参数，设置环境变量
_parser = argparse.ArgumentParser(
    description='敲击检测模型训练',
    add_help=False,  # 延迟到 main 再显示完整帮助
)
_parser.add_argument('--config', type=str, default=None,
                     help='指定 YAML 配置文件路径 (默认: config.yaml)')
_args, _ = _parser.parse_known_args()
if _args.config is not None:
    os.environ['YH_CONFIG_PATH'] = _args.config

import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import (DATA_DIR, DATA_SUBDIR, WINDOW_SIZE, STRIDE,
                    BATCH_SIZE, EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
                    SEED, TRAIN_RATIO, VAL_RATIO,
                    EARLY_STOP_PATIENCE, SCHEDULER_FACTOR, SCHEDULER_PATIENCE,
                    NUM_WORKERS, MODEL_PATH,
                    BRANCH_HIDDEN, MERGE_HIDDEN, DROPOUT, NUM_CLASSES,
                    BACKBONE, RNN_TYPE, RNN_HIDDEN, RNN_LAYERS, RNN_BIDIRECTIONAL)
from model import MultiBranchMLP, multi_task_loss
from dataset import KnockDataset, interval_vote, compute_global_stats, get_all_ids
from loss import ce_loss


def split_ids(ids, train_r=TRAIN_RATIO, val_r=VAL_RATIO, seed=SEED):
    ids = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    train_end = int(n * train_r)
    val_end = int(n * (train_r + val_r))
    return ids[:train_end], ids[train_end:val_end], ids[val_end:]


def main():
    # 重新解析完整参数以支持 --help
    parser = argparse.ArgumentParser(
        description='敲击检测模型训练',
        parents=[_parser],
    )
    parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'{"="*60}')
    print(f'  Config: {os.environ.get("YH_CONFIG_PATH", "config.yaml")}')
    print(f'  Device: {device}')
    print(f'{"="*60}')

    all_ids = get_all_ids()
    train_ids, val_ids, test_ids = split_ids(all_ids)

    g_means, g_stds = compute_global_stats(DATA_DIR, train_ids)

    train_dataset = KnockDataset(DATA_DIR, train_ids, WINDOW_SIZE, STRIDE,
                                 global_means=g_means, global_stds=g_stds)
    val_dataset = KnockDataset(DATA_DIR, val_ids, WINDOW_SIZE, STRIDE,
                               global_means=g_means, global_stds=g_stds)
    test_dataset = KnockDataset(DATA_DIR, test_ids, WINDOW_SIZE, STRIDE,
                                global_means=g_means, global_stds=g_stds)

    labels_arr = train_dataset.labels
    total_points = labels_arr.shape[0] * labels_arr.shape[1]
    pos_points = (labels_arr == 1).sum()
    print(f'Train: {len(train_dataset)} windows | '
          f'Val: {len(val_dataset)} | '
          f'Test: {len(test_dataset)}')
    print(f'Train knock points: {pos_points}/{total_points} '
          f'({pos_points / total_points * 100:.1f}%)')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS)

    model = MultiBranchMLP(window_size=WINDOW_SIZE,
                           branch_hidden=BRANCH_HIDDEN,
                           merge_hidden=MERGE_HIDDEN,
                           dropout=DROPOUT,
                           backbone=BACKBONE,
                           rnn_type=RNN_TYPE,
                           rnn_hidden=RNN_HIDDEN,
                           rnn_layers=RNN_LAYERS,
                           rnn_bidirectional=RNN_BIDIRECTIONAL).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n{"="*60}')
    print(f'  Network Architecture')
    print(f'{"="*60}')
    print(f'  Backbone:       {BACKBONE.upper()}')
    print(f'  Window size:    {WINDOW_SIZE}')
    from dataset import GROUP_INDICES
    print(f'  Input features: {sum(len(gi) for gi in GROUP_INDICES)}')
    if BACKBONE == 'rnn':
        print(f'  RNN type:       {RNN_TYPE.upper()}')
        print(f'  RNN hidden:     {RNN_HIDDEN}')
        print(f'  RNN layers:     {RNN_LAYERS}')
        print(f'  Bidirectional:  {RNN_BIDIRECTIONAL}')
        print(f'  Feature dim:    {model.feature_extractor.output_dim}')
        print(f'  Training mode:  Stateful (跨窗口连续记忆, 截断BPTT)')
    else:
        print(f'  Branch hidden:  {list(BRANCH_HIDDEN)}')
        print(f'  Feature dim:    {model.feature_extractor.output_dim}')
    print(f'  Merge hidden:   {list(MERGE_HIDDEN)}')
    print(f'  Num classes:    {NUM_CLASSES}')
    print(f'  Dropout:        {DROPOUT:.4f}')
    print(f'  Total params:   {total_params:,}')
    print(f'  Trainable:      {trainable_params:,}')
    print(f'{"="*60}\n')

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE
    )

    best_val_loss = float('inf')
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_steps = 0

        epoch_file_order = train_ids.copy()
        random.shuffle(epoch_file_order)

        for fid in epoch_file_order:
            ds = KnockDataset(DATA_DIR, [fid], WINDOW_SIZE, STRIDE,
                              global_means=g_means, global_stds=g_stds)
            h = None
            for i in range(len(ds)):
                x, y = ds[i]
                x, y = x.unsqueeze(0).to(device), y.unsqueeze(0).to(device)
                optimizer.zero_grad()
                logits_1, logits_2, h_new = model.forward_stateful(x, h)
                loss = multi_task_loss(logits_1, logits_2, y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                train_steps += 1
                if isinstance(h_new, tuple):
                    h = (h_new[0].detach(), h_new[1].detach())
                else:
                    h = h_new.detach()

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model.forward_logits(x)
                loss = ce_loss(pred, y)
                val_loss += loss.item()
                pred_cls = pred.argmax(dim=-1)
                correct += (pred_cls == y).sum().item()
                total += y.numel()

        train_loss /= max(train_steps, 1)
        val_loss /= len(val_loader)
        val_acc = correct / total if total > 0 else 0.0

        scheduler.step(val_loss)

        print(f'Epoch {epoch:3d} | '
              f'Train Loss: {train_loss:.4f} | '
              f'Val Loss: {val_loss:.4f} | '
              f'Val Acc: {val_acc:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE:
            print(f'Early stopping at epoch {epoch}')
            break

    print(f'Best epoch: {best_epoch}, Best val loss: {best_val_loss:.4f}')

    # --- 测试集评估 ---
    print('\n=== Test Evaluation ===')
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()

    test_loss = 0.0
    test_correct = 0
    test_total = 0
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model.forward_logits(x)
            test_loss += ce_loss(pred, y).item()
            pred_cls = pred.argmax(dim=-1)
            test_correct += (pred_cls == y).sum().item()
            test_total += y.numel()

    test_loss /= len(test_loader)
    test_acc = test_correct / test_total
    print(f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}')

    # --- 区间投票评估 (stateful RNN 跨窗口连续记忆) ---
    print('\n=== Interval Vote Evaluation (stateful) ===')
    all_preds = []
    with torch.no_grad():
        for fid in test_ids:
            ds = KnockDataset(DATA_DIR, [fid], WINDOW_SIZE, STRIDE)
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
            h = None
            for x, _ in loader:
                x = x.to(device)
                logits_1, logits_2, h = model.forward_stateful(x, h)
                logit_knock = logits_1[..., 1:2] - logits_1[..., 0:1]
                logit_vibration = logits_2[..., 1:2] - logits_2[..., 0:1]
                logit_normal = torch.zeros_like(logit_knock)
                logits_3 = torch.cat([logit_normal, logit_knock, logit_vibration], dim=-1)
                all_preds.append(logits_3.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    results = interval_vote(all_preds, test_ids, DATA_DIR,
                            WINDOW_SIZE, STRIDE)

    total_intervals = 0
    correct_intervals = 0
    for fid, intervals in results.items():
        for _, _, gt, voted in intervals:
            total_intervals += 1
            if gt == voted:
                correct_intervals += 1

    print(f'Interval Vote Accuracy: {correct_intervals}/{total_intervals} '
          f'({correct_intervals / total_intervals * 100:.1f}%)')


if __name__ == '__main__':
    main()
