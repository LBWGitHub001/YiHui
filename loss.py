import torch
import torch.nn as nn


def ce_loss(logits, targets):
    """logits: (batch, window_size, C), targets: (batch, window_size) int"""
    return nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), targets.view(-1)
    )
