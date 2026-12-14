"""Checks identity shrinkage and the exact known-item test."""

import numpy as np

from samestory import alignment


def test_fit_leaves_identity_unchanged_and_recovers_translation():
    source = np.eye(4, dtype=np.float32)
    target = source + np.array([1, 0, 0, -1], dtype=np.float32)
    weight, bias = alignment.fit(source, target, 4)
    np.testing.assert_allclose(weight, np.eye(4))
    np.testing.assert_allclose(source @ weight + bias, target)


def test_hits_excludes_an_item_at_rank_eleven():
    docs = np.arange(11, dtype=np.float32)[:, None]
    queries = np.ones((65, 1), dtype=np.float32)
    rows = np.full(65, 10)
    rows[-1] = 0
    assert alignment.hits(docs, queries, rows) == 64
