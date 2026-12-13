"""Tests for ranking, source movie exclusion, and BM25 persistence."""

import pathlib

import numpy as np
import pytest

from samestory import retrieval


def test_bm25_matches_lab1_formula_after_save(tmp_path: pathlib.Path) -> None:
    texts = iter(["Train, train!", "train red blue", "RED"])
    index = retrieval.BM25.build(texts)
    path = tmp_path / "bm25.npz"
    index.save(path)

    idf = np.log1p(1.5 / 2.5)
    expected = idf * np.array([5 / 3.5, 2.5 / (1 + 1.5 * 1.375)])
    for engine in (index, retrieval.BM25.load(path)):
        rows, scores = engine.search("Train train? missing")
        np.testing.assert_array_equal(rows, [0, 1])
        np.testing.assert_allclose(scores, 2 * expected, rtol=1e-6)


def test_bm25_filters_before_tie_breaking() -> None:
    index = retrieval.BM25.build(["films", "films", "other", "films"])
    rows, _ = index.search("films", k=2, exclude=0)
    np.testing.assert_array_equal(rows, [1, 3])
    assert index.search("missing")[0].size == 0
    assert index.search("films", k=0)[0].size == 0


def test_snapshot_is_checked_only_when_requested(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "bm25.npz"
    retrieval.BM25.build(["city", "cat"]).save(path, "catalog1")
    for engine in (
        retrieval.BM25.load(path),
        retrieval.BM25.load(path, "catalog1"),
    ):
        np.testing.assert_array_equal(engine.search("cat", k=1)[0], [1])
    with pytest.raises(ValueError, match="BM25"):
        retrieval.BM25.load(path, "catalog2")


def test_faiss_expands_only_at_a_tied_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vectors = np.array([[1, 0]] + [[0, 1]] * 4, dtype=np.float32)
    index = retrieval.FaissIndex(vectors)
    depths = []

    def find(query: np.ndarray, depth: int) -> tuple[np.ndarray, np.ndarray]:
        # FAISS can return tied rows in reverse order.
        depths.append(depth)
        rows = np.array([[0, 4, 3, 2, 1]])[:, :depth]
        return (query @ vectors.T)[:, rows[0]], rows

    monkeypatch.setattr(index.index, "search", find)
    np.testing.assert_array_equal(index.search(vectors[0], k=1)[0], [0])
    assert depths == [2]
    rows, _ = index.search(vectors[0], k=2, exclude=0)
    np.testing.assert_array_equal(rows, [1, 2])
    assert depths == [2, 4, 5]
    assert all(len(values) == 0 for values in index.search(vectors[0], k=0))


def test_lexical_top_k_uses_scores_before_row_order() -> None:
    index = retrieval.BM25.build(["city", "city team", "team", "team city"])
    rows, _ = index.search("City team", k=3)
    np.testing.assert_array_equal(rows, [1, 3, 0])


@pytest.mark.parametrize("texts", [[], ["", "..."]])
def test_no_searchable_terms(tmp_path: pathlib.Path, texts: list[str]) -> None:
    path = tmp_path / "index"
    retrieval.BM25.build(texts).save(path)
    rows, scores = retrieval.BM25.load(path).search("missing")
    assert rows.size == scores.size == 0


@pytest.mark.parametrize(
    "index_type", [retrieval.NumpyIndex, retrieval.FaissIndex]
)
def test_exact_search_breaks_ties_at_cutoff_and_preserves_negative_scores(
    index_type: type[retrieval.NumpyIndex | retrieval.FaissIndex],
) -> None:
    vectors = np.array([[0, 1]] * 6 + [[1, 0], [-1, 0]], dtype=np.float32)
    index = index_type(vectors)
    rows, scores = index.search(vectors[6], k=3, exclude=0)
    np.testing.assert_array_equal(rows, [6, 1, 2])
    np.testing.assert_allclose(scores, [1, 0, 0])

    rows, scores = index.search(vectors[6], k=20, exclude=6)
    np.testing.assert_array_equal(rows, [0, 1, 2, 3, 4, 5, 7])
    np.testing.assert_allclose(scores, [0, 0, 0, 0, 0, 0, -1])
    assert index.search(vectors[6], k=0)[0].size == 0


def test_dense_indexes_match_brute_force() -> None:
    rng = np.random.default_rng(20260605)
    vectors = rng.standard_normal((100, 40), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = vectors @ vectors[4]
    best = np.argsort(-scores, kind="stable")[:10]
    for engine in (
        retrieval.NumpyIndex(vectors),
        retrieval.FaissIndex(vectors),
    ):
        rows, actual = engine.search(vectors[4])
        np.testing.assert_array_equal(rows, best)
        np.testing.assert_allclose(actual, scores[best], atol=1e-6)


def test_rrf_uses_one_based_ranks_then_breaks_ties_by_row() -> None:
    rows, scores = retrieval.rrf([9, 6, 4], [6, 9, 2], k=3)
    np.testing.assert_array_equal(rows, [6, 9, 2])
    tied = 1 / 61 + 1 / 62
    np.testing.assert_allclose(scores, [tied, tied, 1 / 63])
    rows, scores = retrieval.rrf([], [7, 5])
    np.testing.assert_array_equal(rows, [7, 5])
    np.testing.assert_allclose(scores, [1 / 61, 1 / 62])
    assert retrieval.rrf([], [])[0].size == 0


@pytest.mark.parametrize("k", [0, -1])
def test_nonpositive_depth_returns_no_rows(k: int) -> None:
    vectors = np.eye(2, dtype=np.float32)
    lexical = retrieval.BM25.build(["hill", "lake"])
    assert lexical.search("hill", k)[0].size == 0
    assert retrieval.NumpyIndex(vectors).search(vectors[0], k)[0].size == 0
    assert retrieval.FaissIndex(vectors).search(vectors[0], k)[0].size == 0
    assert retrieval.rrf([0], [1], k)[0].size == 0
