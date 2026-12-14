"""Unit tests for ONNX pooling, artifact sizing, and single-query timing."""

import pathlib

import numpy as np

from samestory import quantization


def test_mean_pool_numpy_ignores_padding_and_normalizes() -> None:
    hidden = np.array(
        [
            [[3.0, 4.0], [3.0, 4.0], [999.0, -999.0]],
            [[0.0, 2.0], [0.0, 6.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    mask = np.array([[1, 1, 0], [1, 1, 0]], dtype=np.int64)
    pooled = quantization.mean_pool_numpy(hidden, mask)
    expected = np.array([[0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(pooled, expected, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(pooled, axis=1), 1.0, atol=1e-6)


def test_benchmark_single_queries_adds_prefix_and_runs_warmup() -> None:
    seen = []

    def fake_encoder(texts: list[str]) -> np.ndarray:
        seen.extend(texts)
        return np.ones((len(texts), 4), dtype=np.float32) * 0.5

    vecs, times = quantization.benchmark_single_queries(
        fake_encoder, ["a", "b", "c"], warmup=2
    )
    assert seen == ["query: a", "query: b", "query: a", "query: b", "query: c"]
    assert vecs.shape == (3, 4)
    assert len(times) == 3
    assert np.all(times >= 0.0)


def test_onnx_artifact_bytes_counts_external_data(
    tmp_path: pathlib.Path,
) -> None:
    model = tmp_path / "e5.onnx"
    ext = tmp_path / "e5.onnx.data"
    model.write_bytes(b"a" * 10)
    assert quantization.onnx_artifact_bytes(model) == 10
    ext.write_bytes(b"b" * 25)
    assert quantization.onnx_artifact_bytes(model) == 35
