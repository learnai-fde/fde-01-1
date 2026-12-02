"""Precision, recall, and F1 evaluation helpers."""

from __future__ import annotations


def compute_precision_recall(
    relevant_ids: set[str],
    retrieved_ids: list[str],
) -> tuple[float, float]:
    """Compute precision and recall for a list of retrieved item IDs."""
    retrieved_set = set(retrieved_ids)
    tp = len(relevant_ids & retrieved_set)
    fp = len(retrieved_set - relevant_ids)
    fn = len(relevant_ids - retrieved_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall


def f1_score(precision: float, recall: float) -> float:
    """Compute harmonic mean (F1) of precision and recall."""
    if precision < 0.0 or recall < 0.0:
        raise ValueError("Precision and recall must be non-negative")
    denominator = precision + recall
    if denominator == 0.0:
        return 0.0
    return 2.0 * (precision * recall) / denominator
