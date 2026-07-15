import torch
import torch.nn as nn
import torch.nn.functional as F


def ce_loss(logits, targets):
    """logits: (batch, window_size, C), targets: (batch, window_size) int"""
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)), targets.view(-1)
    )


def multi_task_loss(logits_1, logits_2, targets):
    """双头多任务损失: 各头独立做二分类, 求和"""
    labels_1 = (targets == 1).long()
    labels_2 = (targets == 2).long()
    loss_1 = F.cross_entropy(logits_1.view(-1, 2), labels_1.view(-1))
    loss_2 = F.cross_entropy(logits_2.view(-1, 2), labels_2.view(-1))
    return loss_1 + loss_2
