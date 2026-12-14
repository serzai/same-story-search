"""Regression tests for the experiment inputs and exported rankings."""

import numpy as np
import pandas as pd
import pytest

from samestory import batch


def test_block_search_rejects_depth_that_would_include_source():
    docs = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="depth"):
        batch.exact_batch(docs, docs[:1], np.array([0]), depth=3)


def test_block_search_preserves_ties_and_handles_text_queries():
    docs = np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype="f")
    rows, values = batch.exact_batch(
        docs, docs[:2], np.array([-1, 0]), depth=3, chunk=2
    )
    assert rows.tolist() == [[0, 1, 2], [1, 2, 3]]
    assert values.tolist() == [[1, 1, 0], [1, 0, -1]]


def test_export_excludes_padding_and_uses_external_ids(tmp_path):
    batch.write_ranking(
        tmp_path,
        "bm25",
        np.array([3, 5]),
        np.array([10, 11, 12]),
        np.array([[1, 0], [2, -1]]),
        np.array([[5, 1], [1, 0]]),
    )
    saved = pd.read_parquet(tmp_path / "bm25.parquet")
    assert saved.id.tolist() == [11, 10, 12]
    assert saved["rank"].tolist() == [1, 2, 1]


def test_wrong_ids_abort_instead_of_joining_by_position(tmp_path):
    path = tmp_path / "ann.npz"
    np.savez(path, query_ids=[1, 2], rows=[[0], [1]], scores=[[4], [2]])
    with pytest.raises(ValueError, match="order"):
        batch.read_ranking(path, np.array([2, 1]))


@pytest.mark.parametrize(
    ("rows", "scores"),
    [([2, 1], [1, 2]), ([1, 2], [np.nan, 2]), ([1, 2], [1])],
)
def test_gpu_scores_must_match_local_shortlist(
    tmp_path, monkeypatch, rows, scores
):
    monkeypatch.setattr(batch, "AUTO", tmp_path)
    monkeypatch.setattr(batch.dataset, "DATA", tmp_path)
    monkeypatch.setattr(batch.run, "OUTPUT", tmp_path)
    np.save(tmp_path / "ids.npy", [10, 11, 12])
    pd.DataFrame({"query_id": [10], "overview": ["a"]}).to_csv(
        tmp_path / "queries.csv", index=False
    )
    pd.DataFrame({"genres": ["Drama", "Drama", "Comedy"]}).to_parquet(
        tmp_path / "catalog.parquet"
    )
    np.savez(
        tmp_path / "shortlist.npz",
        query_ids=[10],
        rows=[[1, 2]],
        scores=[[2, 1]],
    )
    path = tmp_path / "gpu.npz"
    np.savez(path, query_ids=[10], rows=[rows], scores=[scores])
    with pytest.raises(ValueError, match="shortlist"):
        batch.finalize(False, path)


def test_unconstrained_queries_ignore_genres_and_ablations_differ():
    rows = np.array([[1, 2, 3]] * 2)
    lexical = np.array([[1.0, 3, 2]] * 2)
    logits = np.array([[8.0, 2, 6]] * 2)
    genres = np.array(["Drama", "Drama", "Comedy", "Horror"])
    results = dict(
        batch.variants(rows, lexical, logits, np.array([0, -1]), genres)
    )
    assert results["final"][0][:, 0].tolist() == [3, 1]
    assert results["no_penalty"][0][:, 0].tolist() == [1, 1]
    assert results["no_rerank"][0][:, 0].tolist() == [2, 2]


@pytest.mark.parametrize("blind", [True, False])
def test_scoring_preserves_pairs_after_bucketing(tmp_path, monkeypatch, blind):
    rows = np.random.default_rng(20260605).permutation(30)[None, :]
    np.savez(tmp_path / "shortlist.npz", rows=rows, scores=rows, query_ids=[8])
    docs = ["x" * (i + 1) for i in range(30)]
    queries = pd.DataFrame({"query_id": [8], "text": ["story"]})
    monkeypatch.setattr(batch, "BLIND" if blind else "AUTO", tmp_path)
    monkeypatch.setattr(batch, "questions", lambda _: queries)
    monkeypatch.setattr(batch.dataset, "DATA", tmp_path)
    pd.DataFrame({"overview": docs}).to_parquet(tmp_path / "catalog.parquet")
    calls = []

    def score(query, documents):
        assert query == "story"
        calls.append(len(documents))
        return np.array([len(doc) for doc in documents])

    monkeypatch.setattr(batch.neural, "Reranker", lambda threads: score)
    batch.score_pairs(blind)
    scored, values = batch.read_ranking(tmp_path / "logits.npz", np.array([8]))
    np.testing.assert_array_equal(scored, rows)
    np.testing.assert_array_equal(values, rows + 1)
    assert calls == ([30] if blind else [6] * 5)
