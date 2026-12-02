"""Vector similarity helpers for embedding comparison and note ranking."""

from __future__ import annotations

import math


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length non-zero vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Vectors must have the same dimension")
    if not vec_a:
        raise ValueError("Vectors must not be empty")

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cannot compute cosine similarity for a zero vector")

    return dot / (norm_a * norm_b)


def rank_notes(
    query_vec: list[float],
    notes: list[tuple[str, list[float]]],
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Rank notes by descending cosine similarity to query_vec."""
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must not be negative")

    scored = [
        (doc_id, cosine_similarity(query_vec, doc_vec))
        for doc_id, doc_vec in notes
    ]
    ranked = sorted(scored, key=lambda item: item[1], reverse=True)
    if top_k is not None:
        return ranked[:top_k]
    return ranked
