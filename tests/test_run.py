"""Tests full baseline runs on four movies with non-contiguous TMDB IDs."""

import functools
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from samestory import dataset
from samestory import retrieval
from samestory import run
from samestory import search
from samestory import verify


@pytest.fixture(name="sample")
def make_sample(tmp_path):
    """Writes a small, consistent set of inputs and normalized vectors."""
    movies = pd.DataFrame(
        {
            "id": [9, 15, 108, 121],
            "overview": ["cat mouse", "cat", "dog", "cat rabbit"],
        }
    )
    movies["title"] = movies.overview
    movies["year"] = 2026
    movies.to_parquet(tmp_path / "catalog.parquet")
    dataset.save_queries(tmp_path, movies, {0: {1: 2}, 2: {0: 2}})
    np.save(tmp_path / "ids.npy", movies.id)
    np.save(tmp_path / "query_ids.npy", [9, 108])
    np.save(
        tmp_path / "vectors.npy",
        np.array([[1, 0], [0, 1], [-1, 0], [0.8, 0.6]], "f"),
    )
    np.save(tmp_path / "queries.npy", np.array([[1, 0], [0, 1]], "f"))
    manifest = hashlib.sha256(
        (tmp_path / "manifest.json").read_bytes()
    ).hexdigest()
    (tmp_path / "encoding.json").write_text(
        json.dumps({"manifest_sha256": manifest})
    )
    return tmp_path


def test_artifacts_exclude_self_and_use_external_ids(sample):
    rankings = {}
    for method in ["bm25", "numpy", "faiss", "rrf"]:
        stats = run.run(method, sample, sample, sample)
        assert stats["queries"] == 2 and stats["qps"] > 0
        frame = pd.read_parquet(sample / f"{method}.parquet")
        assert not frame.query_id.eq(frame.id).any()
        assert not frame.duplicated(["query_id", "id"]).any()
        first = frame[frame.query_id == 9]
        assert first["rank"].tolist() == list(range(1, len(first) + 1))
        rankings[method] = first.id.tolist()
    assert rankings["bm25"] == [15, 121]
    assert rankings["numpy"] == rankings["faiss"] == [121, 15, 108]
    assert rankings["rrf"] == [15, 121, 108]
    reference = pd.read_csv(sample / "exact_top10.csv")
    assert (
        reference.id.tolist()
        == pd.read_parquet(sample / "numpy.parquet").id.tolist()
    )


def test_rrf_rejects_an_index_from_another_catalog(sample):
    retrieval.BM25.build(["cat"] * 4).save(sample / "bm25.npz", "other catalog")
    with pytest.raises(ValueError, match="BM25"):
        run.run("rrf", sample, sample, sample)


@pytest.mark.parametrize("filename", ["query_ids", "ids"])
def test_swapped_rows_are_rejected(sample, filename):
    path = sample / f"{filename}.npy"
    np.save(path, np.load(path)[::-1])
    with pytest.raises(ValueError, match="order"):
        run.run("numpy", sample, sample, sample)


def test_wrong_snapshot_is_rejected(sample):
    (sample / "encoding.json").write_text('{"manifest_sha256": "wrong"}')
    with pytest.raises(ValueError, match="manifest"):
        run.run("numpy", sample, sample, sample)


def test_search_by_id_and_text(sample):
    def encode(texts):
        assert texts in (["query: cat mouse"], ["query: кошка"])
        return np.array([[1.0, 0.0]], dtype="f")

    run.run("bm25", sample, sample, sample)
    found = search.search(
        encode, movie_id=9, hybrid=True, data=sample, output=sample
    )
    assert found.id.tolist() == [15, 121, 108]
    found = search.search(encode, text="кошка", data=sample, output=sample)
    assert found.id.tolist() == [9, 121, 15, 108]
    with pytest.raises(ValueError, match="404"):
        search.search(encode, movie_id=404, data=sample, output=sample)


def test_search_cli(sample, monkeypatch, capsys):
    monkeypatch.setattr(
        search,
        "search",
        functools.partial(search.search, data=sample, output=sample),
    )
    monkeypatch.setattr(
        search.encode,
        "Encoder",
        lambda *args: lambda texts: np.array([[1.0, 0.0]], "f"),
    )
    monkeypatch.setattr("sys.argv", ["search", "--id", "9"])
    search.main()
    result = capsys.readouterr().out
    assert "cat rabbit" in result and "cat mouse" not in result
    monkeypatch.setattr("sys.argv", ["search", " "])
    with pytest.raises(SystemExit, match="2"):
        search.main()


def test_check_complete_run_and_corruption(sample):
    for method in ["bm25", "numpy", "faiss", "rrf"]:
        run.run(method, sample, sample, sample)
    stats = verify.verify(sample, sample)
    assert stats["same_top10_order"] == 2
    assert stats["rows"]["numpy"] == 6
    reference = sample / "exact_top10.csv"
    original = reference.read_bytes()
    reference.write_bytes(b"partial")
    with pytest.raises(ValueError, match="reference"):
        verify.verify(sample, sample)
    reference.write_bytes(original)
    ranking = pd.read_parquet(sample / "rrf.parquet")
    ranking.iloc[:-1].to_parquet(sample / "rrf.parquet", index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        verify.verify(sample, sample)
    ranking.loc[0, "id"] = 9
    ranking.to_parquet(sample / "rrf.parquet", index=False)
    with pytest.raises(ValueError, match="rrf"):
        verify.verify(sample, sample)
    np.save(sample / "vectors.npy", np.zeros((4, 2), "f"))
    with pytest.raises(ValueError, match="L2"):
        verify.verify(sample, sample)
