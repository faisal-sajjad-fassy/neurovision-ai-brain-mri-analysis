"""Losses for multi-label (overlapping-region) segmentation."""
from __future__ import annotations

import torch
import torch.nn as nn
from monai.losses import DiceLoss


class DiceBCELoss(nn.Module):
    """Soft Dice (sigmoid, per-channel) + binary cross-entropy with logits."""

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0):
        super().__init__()
        self.dice = DiceLoss(sigmoid=True, smooth_nr=1e-5, smooth_dr=1e-5, batch=True)
        self.bce = nn.BCEWithLogitsLoss()
        self.dw, self.bw = dice_weight, bce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dw * self.dice(logits, target) + self.bw * self.bce(logits, target)


def compute_loss(loss_fn: nn.Module, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Handle DynUNet deep supervision, whose training output is (B, heads, C, ...)."""
    if output.ndim == target.ndim + 1:
        heads = torch.unbind(output, dim=1)
        w = torch.tensor([0.5 ** i for i in range(len(heads))], device=output.device)
        w = w / w.sum()
        return sum(wi * loss_fn(h, target) for wi, h in zip(w, heads))
    return loss_fn(output, target)
