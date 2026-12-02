"""Tests for precision, recall, and F1 score."""

import pytest

from fde_01_1.metrics import compute_precision_recall, f1_score


def test_precision_and_recall_standard_case() -> None:
    relevant = {"A", "B", "C", "D"}
    retrieved = ["A", "B", "E"]

    precision, recall = compute_precision_recall(relevant, retrieved)
    assert precision == pytest.approx(2.0 / 3.0)
    assert recall == pytest.approx(2.0 / 4.0)
    assert f1_score(precision, recall) == pytest.approx(4.0 / 7.0)


def test_precision_and_recall_zero_division_safety() -> None:
    precision, recall = compute_precision_recall(set(), [])
    assert precision == 0.0
    assert recall == 0.0


def test_f1_score_cases() -> None:
    assert f1_score(0.8, 0.5) == pytest.approx((2 * 0.8 * 0.5) / (0.8 + 0.5))
    assert f1_score(0.0, 0.0) == 0.0
    assert f1_score(1.0, 1.0) == pytest.approx(1.0)


def test_f1_score_rejects_out_of_range_inputs() -> None:
    with pytest.raises(ValueError):
        f1_score(-0.1, 0.5)
    with pytest.raises(ValueError):
        f1_score(1.2, 0.5)
    with pytest.raises(ValueError):
        f1_score(0.5, -0.1)
    with pytest.raises(ValueError):
        f1_score(0.5, 1.1)
