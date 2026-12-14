"""Regression tests for inverted lists, exact reranking and persistence."""

import sys

import numpy as np
import pytest

from samestory import ann
from samestory import compression
from samestory import retrieval


def test_spherical_centers_are_reproducible():
    random = np.random.default_rng(20260605)
    vectors = compression.l2_normalize(random.normal(size=(500, 8)))
    centers = ann.train_centers(vectors, nlist=8)
    np.testing.assert_array_equal(centers, ann.train_centers(vectors, 8))
    np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1, atol=1e-6)
    with pytest.raises(ValueError):
        ann.train_centers(vectors, nlist=501)


def test_full_probe_recovers_exact_neighbors(tmp_path):
    random = np.random.default_rng(20260605)
    vectors = compression.l2_normalize(random.normal(size=(120, 8)))
    centers = ann.train_centers(vectors, 5)
    manual = ann.IVFFlat.build(vectors, centers)
    native = ann.faiss_ivf(vectors, centers)
    expected, scores = retrieval.NumpyIndex(vectors).search(
        vectors[42], k=17, exclude=42
    )
    manual.save(tmp_path / "index.npz")
    native.nprobe = 5
    ann.save_index(native, tmp_path / "index.faiss")
    loaded = ann.load_index(tmp_path / "index.faiss")
    assert loaded.index.nprobe == 5
    for engine in (manual, ann.IVFFlat.load(tmp_path / "index.npz"), loaded):
        if isinstance(engine, ann.IVFFlat):
            engine.nprobe = 5
        rows, actual = engine.search(vectors[42], k=17, exclude=42)
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_allclose(actual, scores, atol=1e-6)


def test_one_probe_skips_other_cells_and_preserves_tie_order():
    vectors = np.array([[0, 1], [1, 0], [1, 0], [0, 1]], dtype="f")
    index = ann.IVFFlat.build(vectors, np.eye(2, dtype="f"))
    np.testing.assert_array_equal(index.search(vectors[1])[0], [1, 2])
    np.testing.assert_array_equal(index.search(vectors[0], exclude=0)[0], [3])
    index.nprobe = 2
    query = np.ones(2, dtype="f")
    np.testing.assert_array_equal(
        index.search(query, k=2, exclude=0)[0], [1, 2]
    )


def test_rerank_uses_only_valid_shortlisted_rows():
    class Fake:
        def search(self, query, k):
            assert k >= 4
            rows = np.array([[1, 2, 0, -1]])
            return np.array([[1.0, 0.9, 0.8, -9.0]]), rows

    docs = np.eye(4, dtype="f")
    engine = ann.FaissSearch(Fake(), vectors=docs, shortlist=3)
    query = np.array([1.0, 0.0, 0.5, 0.0], dtype="f")
    rows, scores = engine.search(query, k=2, exclude=1)
    np.testing.assert_array_equal(rows, [0, 2])
    np.testing.assert_array_equal(scores, [1.0, 0.5])
    assert engine.search(query, k=0)[0].size == 0


def test_native_tie_break_happens_before_removing_extra_neighbor():
    docs = np.tile(np.array([[1.0, 0.0]], dtype="f"), (100, 1))
    engine = ann.FaissSearch(ann.faiss_ivf(docs, docs[:1]))
    rows, _ = engine.search(docs[0], k=5, exclude=38)
    np.testing.assert_array_equal(rows, np.arange(5))


def test_native_ivf_expands_a_tie_across_cells():
    docs = np.array([[0, 1], [1, 0]] * 10, dtype="f")
    native = ann.faiss_ivf(docs, np.eye(2, dtype="f"))
    native.nprobe = 2
    engine = ann.FaissSearch(native)
    rows, _ = engine.search(np.ones(2, dtype="f"), k=5)
    np.testing.assert_array_equal(rows, np.arange(5))


def test_grid_names_are_unique_and_all_index_families_present():
    from samestory import ann_benchmark

    grid = ann_benchmark.configurations()
    assert len({spec.name for spec in grid}) == len(grid)
    assert ann_benchmark.Setting("pq", m=32, value=ann_benchmark.CELLS) in grid
    assert {spec.kind for spec in grid} >= {
        "numpy",
        "flat",
        "manual",
        "ivf",
        "pq",
        "hnsw",
        "sq8",
        "ivfsq8",
    }


def test_exact_batch_keeps_catalog_rows_and_excludes_source():
    from samestory import ann_benchmark

    vectors = np.eye(4, dtype="f")
    index = retrieval.NumpyIndex(vectors)
    rows, scores, elapsed = ann_benchmark.search_batch(
        index, vectors[[2, 0]], np.array([2, 0]), depth=2
    )
    np.testing.assert_array_equal(rows, [[0, 1], [1, 2]])
    np.testing.assert_array_equal(scores, np.zeros((2, 2)))
    assert np.all(elapsed >= 0)


def test_empty_slots_in_a_small_ivf_cell_count_as_misses():
    from samestory import ann_benchmark
    from samestory import ann_report

    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype="f")
    index = ann.IVFFlat.build(vectors, np.eye(2, dtype="f"))
    rows, scores, _ = ann_benchmark.search_batch(
        index, vectors[:1], np.array([0]), depth=3, allow_partial=True
    )
    assert rows.tolist() == [[1, -1, -1]]
    assert np.isneginf(scores[0, 1:]).all()
    result = ann_report.measure(
        np.arange(4), np.array([0]), rows, np.array([[1, 2, 3]]), {0: {3: 1}}
    )
    assert result["ann_recall@100"].iat[0] == pytest.approx(1 / 3)
    assert result["ndcg@10"].iat[0] == 0


def test_metrics_compare_rows_as_external_ids():
    from samestory import ann_report

    qids = np.array([901, 243])
    ids = np.array([12, 21, 243, 901])
    rows = np.array([[0, 1], [1, 0]])
    reference = np.array([[0, 2], [1, 0]])
    qrels = {901: {12: 2}, 243: {12: 1}}
    result = ann_report.measure(ids, qids, rows, reference, qrels)
    np.testing.assert_array_equal(result["ann_recall@10"], [0.5, 1])
    np.testing.assert_array_equal(result["mrr@10"], [1, 0.5])
    with pytest.raises(ValueError):
        ann_report.measure(ids, qids, rows - 1, reference, qrels)


@pytest.mark.parametrize("cells", [5, 270])
def test_faiss_sq8_reuses_iteration1_quantization(cells, tmp_path):
    rng = np.random.default_rng(20260605)
    vectors = compression.l2_normalize(rng.normal(size=(500, 32)))
    scalar = compression.ScalarQuantizer8.fit(vectors)
    decoded = scalar.decode(scalar.encode(vectors))
    native = ann.faiss_ivf(vectors, vectors[:cells], scalar=True)
    native.nprobe = cells
    ann.save_index(native, tmp_path / "sq8.faiss")
    engine = ann.load_index(tmp_path / "sq8.faiss")
    rows, scores = engine.search(vectors[0], k=len(vectors))
    np.testing.assert_array_equal(np.sort(rows), np.arange(len(vectors)))
    np.testing.assert_allclose(scores, decoded[rows] @ vectors[0], atol=1e-6)


def test_frontier_discards_dominated_points_and_ties():
    import pandas as pd

    from samestory import ann_report

    points = pd.DataFrame({"x": [2, 1, 3, 5, 5], "y": [2, 1, 2, 2, 3]})
    minimum = ann_report.frontier(points, "x", "y")
    maximum = ann_report.frontier(points, "x", "y", maximize_x=True)
    assert minimum.index.tolist() == [1, 0, 4]
    assert maximum.index.tolist() == [4]


def test_service_candidates_survive_a_build_and_reload(tmp_path, monkeypatch):
    from samestory import ann_benchmark as benchmark

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(benchmark, "CELLS", 4)
    monkeypatch.setattr(
        benchmark, "SELECTED", benchmark.Setting("ivf", value=4)
    )
    benchmark.COMPRESSED.mkdir(parents=True)
    vectors = np.random.default_rng(20260605).normal(size=(300, 256))
    vectors = compression.l2_normalize(vectors)
    ids = np.arange(len(vectors)) + 500
    sources = [12, 4]
    np.save("outputs/ids.npy", ids)
    np.save("outputs/query_ids.npy", ids[sources])
    np.save(benchmark.COMPRESSED / "pca_256_fp32.npy", vectors)
    np.save(benchmark.COMPRESSED / "queries_256_fp32.npy", vectors[sources])
    for action in ("build", "run", "serve"):
        monkeypatch.setattr(
            sys, "argv", ["ann", action, benchmark.SELECTED.name]
        )
        benchmark.main()
    engine = ann.load_index()
    with np.load(ann.DIRECTORY / "top200.npz") as result:
        np.testing.assert_array_equal(result["query_ids"], ids[sources])
        assert result["rows"].shape == (2, 200)
        for i, source in enumerate(sources):
            rows, scores = engine.search(vectors[source], 200, exclude=source)
            assert source not in rows
            np.testing.assert_array_equal(rows, result["rows"][i])
            np.testing.assert_array_equal(scores, result["scores"][i])
