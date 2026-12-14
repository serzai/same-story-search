"""Behavior of the SameStory shortlist, loss of a source and genre penalty."""

import numpy as np
import pytest

from samestory import cascade


def test_year_bonus_has_a_cap_and_a_ten_year_half_life():
    years = np.array([2006, 2016, 2026, 2027])
    np.testing.assert_allclose(
        cascade.year_bonus(years), [0.03, 0.06, 0.12, 0.12]
    )


def test_penalty_applies_before_final_cutoff_and_breaks_ties_by_row():
    rows = np.array([3, 5, 1, 0])
    scores = np.array([10.0, 7.0, 7.0, -2.0])
    overlap = np.array([1.0, 0.0, 0.0, 1 / 3])
    raw, _ = cascade.rerank(rows, scores, overlap, 0, k=2)
    penalized, values = cascade.rerank(rows, scores, overlap, 0.5, k=2)
    assert raw.tolist() == [3, 1]
    assert penalized.tolist() == [1, 5]
    np.testing.assert_allclose(values, [0.75, 0.75])


def test_jaccard_is_disabled_without_source_genres():
    genres = ["Drama, Mystery", "Action", "Drama"]
    assert cascade.overlaps("", genres).tolist() == [0, 0, 0]
    np.testing.assert_allclose(
        cascade.overlaps("Drama, Crime", genres), [1 / 3, 0, 1 / 2]
    )


def test_constant_logits_and_single_candidate():
    rows = np.array([3, 2, 1])
    order, scores = cascade.rerank(rows, np.ones(3), np.zeros(3), 1.0)
    assert order.tolist() == [1, 2, 3]
    assert np.isfinite(scores).all()
    assert cascade.rerank(rows[:1], scores[:1], scores[:1], 0)[0][0] == 3


def test_top_30_cutoff_and_input_order():
    ids = np.arange(250)
    rows, _ = cascade.fuse(ids[:200], ids[50:])
    assert len(rows) == 100
    assert rows[0] == 50
    assert len(np.unique(rows)) == 100


def test_tokenizer_disallows_empty_set_of_documents():
    from samestory import neural

    with pytest.raises(ValueError, match="empty"):
        neural.batch_inputs([])
