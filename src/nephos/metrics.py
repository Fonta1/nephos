"""Confusion matrix, F1 and MCC."""

import torch

from nephos.data import IGNORE_INDEX


def confusion_matrix(
    prediction: torch.Tensor, target: torch.Tensor, num_classes: int = 4
) -> torch.Tensor:
    """Count pixels per true class (rows) and predicted class (columns)."""
    valid = target != IGNORE_INDEX
    index = num_classes * target[valid] + prediction[valid]
    counts = torch.bincount(index, minlength=num_classes**2)
    return counts.view(num_classes, num_classes)


def f1_and_mcc(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return F1 and MCC of each class against all the others."""
    matrix = matrix.double()
    tp = matrix.diag()
    fn = matrix.sum(dim=1) - tp
    fp = matrix.sum(dim=0) - tp
    tn = matrix.sum() - tp - fn - fp
    f1 = 2 * tp / (2 * tp + fp + fn)
    product = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    return f1, (tp * tn - fp * fn) / product.sqrt()
