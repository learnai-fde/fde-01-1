"""Tests for precision, recall, and F1 score."""

import pytest

from fde_01_1.metrics import compute_precision_recall, f1_score


def test_precision_and_recall_standard_case() -> None:
    relevant = {"doc-1", "doc-2", "doc-3", "doc-4"}
    retrieved = ["doc-1", "doc-2", "doc-9"]

    precision, recall = compute_precision_recall(relevant, retrieved)
    assert precision == pytest.approx(2.0 / 3.0)
    assert recall == pytest.approx(2.0 / 4.0)


def test_precision_and_recall_zero_division_safety() -> None:
    precision, recall = compute_precision_recall(set(), [])
    assert precision == 0.0
    assert recall == 0.0


def test_f1_score_cases() -> None:
    assert f1_score(0.8, 0.5) == pytest.approx((2 * 0.8 * 0.5) / (0.8 + 0.5))
    assert f1_score(0.0, 0.0) == 0.0
    assert f1_score(1.0, 1.0) == pytest.approx(1.0)
