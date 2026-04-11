from __future__ import annotations

import torch


def compute_segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute dataset-facing binary segmentation metrics from raw logits."""
    predictions = (torch.sigmoid(logits) >= threshold).float()
    targets = targets.float()

    predictions = predictions.flatten(1)
    targets = targets.flatten(1)

    true_positive = (predictions * targets).sum(dim=1)
    false_positive = (predictions * (1.0 - targets)).sum(dim=1)
    false_negative = ((1.0 - predictions) * targets).sum(dim=1)

    dice = ((2.0 * true_positive + 1e-6) / (2.0 * true_positive + false_positive + false_negative + 1e-6)).mean()
    iou = ((true_positive + 1e-6) / (true_positive + false_positive + false_negative + 1e-6)).mean()
    precision = ((true_positive + 1e-6) / (true_positive + false_positive + 1e-6)).mean()
    recall = ((true_positive + 1e-6) / (true_positive + false_negative + 1e-6)).mean()

    return {
        "dice": float(dice.item()),
        "iou": float(iou.item()),
        "precision": float(precision.item()),
        "recall": float(recall.item()),
    }
