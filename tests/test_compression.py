"""Unit tests for PCA projection, FP16 search, and SQ8 quantization."""

import pathlib

import numpy as np

from samestory import compression
from samestory import retrieval


def _synthetic_vectors(n: int = 200, d: int = 32) -> np.ndarray:
    rng = np.random.default_rng(20260605)
    # Create low-rank structure so PCA captures most variance cleanly.
    latent = rng.standard_normal((n, 8)).astype(np.float32)
    basis = rng.standard_normal((8, d)).astype(np.float32)
    noise = 0.05 * rng.standard_normal((n, d)).astype(np.float32)
    return compression.l2_normalize(latent @ basis + noise)


def test_pca_projector_orthonormality_normalization_and_roundtrip(
    tmp_path: pathlib.Path,
) -> None:
    docs = _synthetic_vectors(300, 32)
    pca = compression.PCAProjector.fit(docs, max_dim=16)

    gram = pca.components @ pca.components.T
    np.testing.assert_allclose(gram, np.eye(16), atol=1e-5)
    assert np.all(np.diff(pca.explained_variance) <= 1e-7)

    reduced = pca.transform(docs, dim=8)
    assert reduced.shape == (300, 8)
    assert reduced.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(reduced, axis=1), 1.0, atol=1e-5)

    path = tmp_path / "pca.npz"
    pca.save(path)
    loaded = compression.PCAProjector.load(path)
    np.testing.assert_allclose(
        loaded.transform(docs, dim=8), reduced, atol=1e-6
    )


def test_chunked_fp16_matches_fp32_search() -> None:
    docs = _synthetic_vectors(150, 24)
    query = docs[5]
    fp32_rows, fp32_scores = retrieval.NumpyIndex(docs).search(
        query, k=10, exclude=5
    )
    fp16_docs = compression.convert_to_fp16(docs)
    fp16_rows, fp16_scores = compression.ChunkedFloat16Index(
        fp16_docs, chunk_size=32
    ).search(query, k=10, exclude=5)

    assert fp16_docs.dtype == np.float16
    assert 5 not in fp16_rows
    np.testing.assert_allclose(fp16_scores, fp32_scores, atol=5e-3)
    overlap = len(set(fp32_rows.tolist()) & set(fp16_rows.tolist()))
    assert overlap >= 9


def test_sq8_quantizer_algebra_matches_dequantized_dot_product(
    tmp_path: pathlib.Path,
) -> None:
    docs = _synthetic_vectors(180, 32)
    query = docs[3]
    sq8 = compression.ScalarQuantizer8.fit(docs)
    codes = sq8.encode(docs)
    assert codes.dtype == np.uint8

    decoded = sq8.decode(codes)
    expected_rows, expected_scores = retrieval.NumpyIndex(decoded).search(
        query, k=10, exclude=3
    )
    actual_rows, actual_scores = compression.SQ8Index(
        codes, sq8, chunk_size=40
    ).search(query, k=10, exclude=3)

    np.testing.assert_array_equal(actual_rows, expected_rows)
    np.testing.assert_allclose(actual_scores, expected_scores, atol=1e-5)

    # Also verify persistence and closeness to exact FP32 scores.
    path = tmp_path / "sq8.npz"
    sq8.save(path)
    reloaded = compression.ScalarQuantizer8.load(path)
    np.testing.assert_allclose(reloaded.vmin, sq8.vmin)
    np.testing.assert_allclose(reloaded.scale, sq8.scale)

    fp32_rows, _ = retrieval.NumpyIndex(docs).search(query, k=10, exclude=3)
    assert len(set(fp32_rows.tolist()) & set(actual_rows.tolist())) >= 8

    # Batched streaming search must match single-query search identically.
    batch_rows, batch_scores = compression.SQ8Index(
        codes, sq8, chunk_size=40
    ).search_batch(docs[[3, 7]], k=10, exclude_rows=[3, 7])
    np.testing.assert_array_equal(batch_rows[0], actual_rows)
    np.testing.assert_allclose(batch_scores[0], actual_scores, atol=1e-5)

    fp16_docs = compression.convert_to_fp16(docs)
    fp16_idx = compression.ChunkedFloat16Index(fp16_docs, chunk_size=40)
    r_single, s_single = fp16_idx.search(docs[7], k=10, exclude=7)
    r_batch, s_batch = fp16_idx.search_batch(
        docs[[3, 7]], k=10, exclude_rows=[3, 7]
    )
    np.testing.assert_array_equal(r_batch[1], r_single)
    np.testing.assert_allclose(s_batch[1], s_single, atol=1e-5)
