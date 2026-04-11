from __future__ import annotations

import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    """Blend pixel-wise BCE with overlap-based Dice loss."""
    def __init__(self, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)

        # Dice is computed on probabilities so boundary overlap affects the loss directly.
        probabilities = torch.sigmoid(logits)
        probabilities = probabilities.flatten(1)
        targets = targets.flatten(1)

        intersection = (probabilities * targets).sum(dim=1)
        denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
        dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()

        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss
