import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from model import MultiBranchMLP
from dataset import KnockDataset, interval_vote, compute_global_stats
from loss import ce_loss


def split_ids(ids, train_r=0.7, val_r=0.15, seed=42):
    ids = sorted(ids)
    random.seed(seed)
    random.shuffle(ids)
    n = len(ids)
    train_end = int(n * train_r)
    val_end = int(n * (train_r + val_r))
    return ids[:train_end], ids[train_end:val_end], ids[val_end:]


def main():
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data_dir = 'cleaned_data'
    window_size = 32
    stride = 10
    batch_size = 64
    epochs = 80
    lr = 1e-3
    patience = 10
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    all_ids = sorted(
        int(f.split('_')[0])
        for f in os.listdir(os.path.join(data_dir, 'data'))
        if f.endswith('_selected.csv')
    )
    train_ids, val_ids, test_ids = split_ids(all_ids, train_r=0.7, val_r=0.15,
                                              seed=42)

    g_means, g_stds = compute_global_stats(data_dir, train_ids)

    train_dataset = KnockDataset(data_dir, train_ids, window_size, stride,
                                 global_means=g_means, global_stds=g_stds)
    val_dataset = KnockDataset(data_dir, val_ids, window_size, stride,
                               global_means=g_means, global_stds=g_stds)
    test_dataset = KnockDataset(data_dir, test_ids, window_size, stride,
                                global_means=g_means, global_stds=g_stds)

    labels_arr = train_dataset.labels
    total_points = labels_arr.shape[0] * labels_arr.shape[1]
    pos_points = (labels_arr == 1).sum()
    print(f'Train: {len(train_dataset)} windows | '
          f'Val: {len(val_dataset)} | '
          f'Test: {len(test_dataset)}')
    print(f'Train knock points: {pos_points}/{total_points} '
          f'({pos_points / total_points * 100:.1f}%)')

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0)

    model = MultiBranchMLP(window_size=window_size,
                           branch_hidden=(64, 48),
                           merge_hidden=(128, 64),
                           dropout=0.3).to(device)
    criterion = ce_loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    best_val_loss = float('inf')
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = criterion(pred, y)
                val_loss += loss.item()
                pred_cls = pred.argmax(dim=-1)
                correct += (pred_cls == y).sum().item()
                total += y.numel()

        train_loss /= len(train_loader)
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
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            no_improve += 1

        if no_improve >= patience:
            print(f'Early stopping at epoch {epoch}')
            break

    print(f'Best epoch: {best_epoch}, Best val loss: {best_val_loss:.4f}')

    # --- 测试集评估 ---
    print('\n=== Test Evaluation ===')
    model.load_state_dict(torch.load('best_model.pth', weights_only=True))
    model.eval()

    test_loss = 0.0
    test_correct = 0
    test_total = 0
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0)
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            test_loss += criterion(pred, y).item()
            pred_cls = pred.argmax(dim=-1)
            test_correct += (pred_cls == y).sum().item()
            test_total += y.numel()

    test_loss /= len(test_loader)
    test_acc = test_correct / test_total
    print(f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}')

    # --- 区间投票评估 ---
    print('\n=== Interval Vote Evaluation ===')
    all_preds = []
    with torch.no_grad():
        for fid in test_ids:
            ds = KnockDataset(data_dir, [fid], window_size, stride)
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                num_workers=0)
            for x, _ in loader:
                x = x.to(device)
                pred = model(x)
                all_preds.append(pred.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    results = interval_vote(all_preds, test_ids, data_dir, window_size, stride)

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
