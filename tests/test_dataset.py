"""Tests the integrity of the iteration 0 dataset and its foreign keys."""

import pandas as pd
import pytest

from samestory import dataset


def test_dataset_uses_tmdb_ids_and_checks_source(tmp_path):
    movies = pd.DataFrame({"id": [12, 72, 140], "overview": ["a", "b", "c"]})
    movies.to_parquet(tmp_path / "catalog.parquet")
    dataset.save_queries(tmp_path, movies, {2: {1: 1, 0: 2}})

    assert pd.read_csv(tmp_path / "queries.csv").values.tolist() == [[140, "c"]]
    assert pd.read_csv(tmp_path / "qrels.csv").values.tolist() == [
        [140, 12, 2],
        [140, 72, 1],
    ]
    dataset.check(tmp_path)
    (tmp_path / "queries.csv").write_text("different query")
    with pytest.raises(ValueError, match="queries.csv"):
        dataset.check(tmp_path)


def test_reject_incomplete_catalog(tmp_path):
    movies = pd.DataFrame(
        {"id": [1], "overview": ["a"], "genres": ["a"], "keywords": ["a"]}
    )
    movies.to_parquet(tmp_path / "catalog.parquet")
    with pytest.raises(ValueError, match="500,000"):
        dataset.prepare(tmp_path)
