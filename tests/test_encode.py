"""Tests E5 pooling and the order of exported IDs without model downloads."""

import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from samestory import encode


def test_padding_is_ignored_before_normalization():
    # On macOS, FAISS and PyTorch ship separate copies of libomp.
    subprocess.run([sys.executable, "-m", "tests.test_encode"], check=True)


if __name__ == "__main__":
    import torch

    hidden = torch.tensor([[[3.0, 0.0], [0.0, 4.0], [20.0, 60.0]]])
    mask = torch.tensor([[1, 1, 0]])
    torch.testing.assert_close(
        encode.mean_pool(hidden, mask), torch.tensor([[0.6, 0.8]])
    )


def test_batches_use_the_right_prefix_and_restore_row_order(tmp_path):
    movies = pd.DataFrame(
        {
            "id": [5, 90, 312],
            "overview": ["long overview", "x", "short"],
            "keywords": ["secret"] * 3,
        }
    )
    queries = pd.DataFrame(
        {"query_id": [312, 5], "overview": ["short", "long overview"]}
    )
    movies.to_parquet(tmp_path / "catalog.parquet")
    queries.to_csv(tmp_path / "queries.csv", index=False)

    def fake(texts):
        return np.array(
            [[len(s), int(s.startswith("query: "))] for s in texts],
            dtype=np.float32,
        )

    encode.export(tmp_path, tmp_path, fake, batch_size=2)
    np.testing.assert_array_equal(np.load(tmp_path / "ids.npy"), [5, 90, 312])
    np.testing.assert_array_equal(np.load(tmp_path / "query_ids.npy"), [312, 5])
    np.testing.assert_array_equal(
        np.load(tmp_path / "vectors.npy"), [[22, 0], [10, 0], [14, 0]]
    )
    np.testing.assert_array_equal(
        np.load(tmp_path / "queries.npy"), [[12, 1], [20, 1]]
    )


def test_one_batch_keeps_a_matrix():
    assert encode.encode_batch(
        ["short"], "query", lambda x: np.ones((len(x), 2)), 2
    ).shape == (1, 2)


def test_verify_changed_input_before_encoding(tmp_path):
    (tmp_path / "manifest.json").write_text(
        '{"sha256":{"catalog.parquet":"wrong"}}'
    )
    (tmp_path / "catalog.parquet").write_text("edited")
    with pytest.raises(ValueError, match="catalog.parquet"):
        encode.verify_source(tmp_path)


def test_kaggle_requires_gpu_and_finds_nested_sources(tmp_path):
    with pytest.raises(RuntimeError, match="GPU"):
        encode.locations(tmp_path, "cpu")
    nested = tmp_path / "input" / "datasets" / "serzai" / "movies"
    nested.mkdir(parents=True)
    (nested / "catalog.parquet").touch()
    assert encode.locations(tmp_path, "cuda") == (nested, tmp_path / "working")
    assert encode.locations(tmp_path / "absent", "cpu") == (
        pathlib.Path("data"),
        pathlib.Path("outputs"),
    )
