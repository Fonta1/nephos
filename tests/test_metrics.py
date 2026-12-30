"""Tests for the confusion matrix, F1 and MCC."""

import torch

from nephos.data import IGNORE_INDEX
from nephos.metrics import confusion_matrix, f1_and_mcc

MATRIX = torch.tensor([[2, 1], [1, 1]])


def test_confusion_matrix_counts_pixels_and_skips_padding() -> None:
    target = torch.tensor([0, 0, 0, 1, 1, IGNORE_INDEX])
    prediction = torch.tensor([0, 0, 1, 1, 0, 1])

    matrix = confusion_matrix(prediction, target, num_classes=2)

    assert torch.equal(matrix, MATRIX)


def test_f1_and_mcc_match_hand_computed_values() -> None:
    f1, mcc = f1_and_mcc(MATRIX)

    assert torch.allclose(f1, torch.tensor([2 / 3, 1 / 2], dtype=torch.float64))
    assert torch.allclose(mcc, torch.tensor([1 / 6, 1 / 6], dtype=torch.float64))


def test_scores_do_not_overflow_with_many_pixels() -> None:
    f1, mcc = f1_and_mcc(MATRIX)
    f1_large, mcc_large = f1_and_mcc(MATRIX * 10**8)

    assert torch.allclose(f1_large, f1)
    assert torch.allclose(mcc_large, mcc)


def test_perfect_prediction_scores_one() -> None:
    f1, mcc = f1_and_mcc(torch.diag(torch.tensor([5, 3])))

    assert torch.equal(f1, torch.ones(2, dtype=torch.float64))
    assert torch.allclose(mcc, torch.ones(2, dtype=torch.float64))
