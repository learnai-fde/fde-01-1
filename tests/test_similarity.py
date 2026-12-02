"""Tests for cosine similarity and note ranking."""

import pytest

from fde_01_1.similarity import cosine_similarity, rank_notes


def test_cosine_similarity_identical_and_orthogonal() -> None:
    assert cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_similarity_rejects_mismatched_or_zero_vectors() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0])

    with pytest.raises(ValueError):
        cosine_similarity([], [])

    with pytest.raises(ValueError):
        cosine_similarity([0.0, 0.0], [1.0, 1.0])


def test_rank_notes_orders_by_similarity_and_top_k() -> None:
    query = [1.0, 0.5, 0.0]
    notes = [
        ("note-unrelated", [0.0, 0.0, 1.0]),
        ("note-close", [0.95, 0.5, 0.0]),
        ("note-mid", [0.6, 0.6, 0.2]),
    ]

    ranked = rank_notes(query, notes)
    assert [doc_id for doc_id, _ in ranked] == [
        "note-close",
        "note-mid",
        "note-unrelated",
    ]
    assert ranked[0][1] > ranked[1][1] > ranked[2][1]

    top_two = rank_notes(query, notes, top_k=2)
    assert len(top_two) == 2
    assert top_two[0][0] == "note-close"
