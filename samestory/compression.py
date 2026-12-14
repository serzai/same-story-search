"""Vector compression and search for Iteration 1 (Exp. 2).

Implements exact chunked PCA fitted strictly on document embeddings, FP16
storage with chunked BLAS scoring, and per-dimension affine SQ8 (uint8)
quantization with algebraic query-side scaling.
"""

from collections.abc import Sequence
import dataclasses
import pathlib
from typing import Self

import numpy as np

from samestory import retrieval

CHUNK_SIZE = 32_768


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalizes each row in float32, guarding against zero vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


@dataclasses.dataclass
class PCAProjector:
    """Deterministic PCA projector trained on document embeddings only.

    Attributes:
        mean: Per-dimension document mean vector of shape (input_dim,).
        components: Top principal axes of shape (max_dim, input_dim), float32.
        explained_variance: Eigenvalues matching components.
        total_variance: Sum of all eigenvalues of the full covariance matrix.
    """

    mean: np.ndarray
    components: np.ndarray
    explained_variance: np.ndarray
    total_variance: float

    @classmethod
    def fit(cls, vectors: np.ndarray, max_dim: int = 384) -> Self:
        """Fits exact PCA via chunked covariance accumulation on documents.

        Args:
            vectors: Document embedding matrix (n_docs, dim).
            max_dim: Maximum number of principal components to retain.

        Returns:
            Fitted PCAProjector with orthonormal rows in components.
        """
        n_docs, dim = vectors.shape
        if max_dim <= 0 or max_dim > dim:
            raise ValueError(f"max_dim must be in [1, {dim}], got {max_dim}")

        mean = np.zeros(dim, dtype=np.float64)
        for start in range(0, n_docs, CHUNK_SIZE):
            block = np.asarray(
                vectors[start : start + CHUNK_SIZE], dtype=np.float64
            )
            mean += block.sum(axis=0)
        mean /= n_docs

        cov = np.zeros((dim, dim), dtype=np.float64)
        for start in range(0, n_docs, CHUNK_SIZE):
            block = np.asarray(
                vectors[start : start + CHUNK_SIZE], dtype=np.float64
            )
            centered = block - mean
            cov += centered.T @ centered
        cov /= max(n_docs - 1, 1)

        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        # Fix eigenvector sign deterministically by largest-magnitude entry.
        top_vecs = eigvecs[:, order[:max_dim]].T.copy()
        for row in top_vecs:
            if row[np.argmax(np.abs(row))] < 0.0:
                row *= -1.0

        return cls(
            mean=mean.astype(np.float32),
            components=top_vecs.astype(np.float32),
            explained_variance=eigvals[:max_dim].astype(np.float64),
            total_variance=float(eigvals.sum()),
        )

    def transform(
        self,
        vectors: np.ndarray,
        dim: int,
        *,
        dtype: np.dtype | type = np.float32,
        normalize: bool = True,
    ) -> np.ndarray:
        """Projects vectors to dim components and optionally L2-normalizes."""
        if dim <= 0 or dim > len(self.components):
            raise ValueError(f"dim must be in [1, {len(self.components)}]")
        proj = self.components[:dim].T
        out = np.empty((len(vectors), dim), dtype=dtype)
        for start in range(0, len(vectors), CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, len(vectors))
            block = np.asarray(vectors[start:end], dtype=np.float32) - self.mean
            reduced = block @ proj
            if normalize:
                reduced = l2_normalize(reduced)
            out[start:end] = reduced.astype(dtype, copy=False)
        return out

    def save(self, path: pathlib.Path) -> None:
        """Saves PCA parameters to an NPZ archive without pickle."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            mean=self.mean,
            components=self.components,
            explained_variance=self.explained_variance,
            total_variance=np.asarray(self.total_variance, dtype=np.float64),
        )

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Loads a saved PCAProjector from an NPZ archive."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                mean=data["mean"],
                components=data["components"],
                explained_variance=data["explained_variance"],
                total_variance=float(data["total_variance"].item()),
            )


@dataclasses.dataclass
class ScalarQuantizer8:
    """Per-dimension affine uniform 8-bit quantizer (uint8, 256 levels).

    Each coordinate x_j is calibrated on documents via min/max bounds and
    mapped to c_j = round(clip((x_j - vmin_j) / scale_j, 0, 255)).
    Inner products avoid full-matrix float32 reconstruction via:
      x_hat . q = (vmin . q) + sum_j c_j * (scale_j * q_j).

    Attributes:
        vmin: Per-dimension lower bound of shape (dim,), float32.
        scale: Per-dimension step size (vmax - vmin) / 255, float32.
    """

    vmin: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, vectors: np.ndarray) -> Self:
        """Calibrates per-dimension min/max bounds over all document rows."""
        dim = vectors.shape[1]
        vmin = np.full(dim, np.inf, dtype=np.float32)
        vmax = np.full(dim, -np.inf, dtype=np.float32)
        for start in range(0, len(vectors), CHUNK_SIZE):
            block = np.asarray(
                vectors[start : start + CHUNK_SIZE], dtype=np.float32
            )
            np.minimum(vmin, block.min(axis=0), out=vmin)
            np.maximum(vmax, block.max(axis=0), out=vmax)
        span = np.maximum(vmax - vmin, 1e-12)
        return cls(vmin=vmin, scale=(span / 255.0).astype(np.float32))

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """Quantizes vectors to uint8 codes in chunks."""
        n_docs, dim = vectors.shape
        codes = np.empty((n_docs, dim), dtype=np.uint8)
        inv_scale = (1.0 / self.scale).astype(np.float32)
        for start in range(0, n_docs, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, n_docs)
            block = np.asarray(vectors[start:end], dtype=np.float32)
            scaled = np.rint((block - self.vmin) * inv_scale)
            codes[start:end] = np.clip(scaled, 0.0, 255.0).astype(np.uint8)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Reconstructs approximate float32 vectors from uint8 codes."""
        return self.vmin + codes.astype(np.float32) * self.scale

    def save(self, path: pathlib.Path) -> None:
        """Saves SQ8 calibration bounds to an NPZ archive."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, vmin=self.vmin, scale=self.scale)

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Loads SQ8 calibration bounds from an NPZ archive."""
        with np.load(path, allow_pickle=False) as data:
            return cls(vmin=data["vmin"], scale=data["scale"])


def _merge_top_k(
    best_rows: np.ndarray,
    best_scores: np.ndarray,
    cand_rows: np.ndarray,
    cand_scores: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Merges two candidate sets, keeping top-k with smaller-row tie-break."""
    all_rows = np.concatenate([best_rows, cand_rows])
    all_scores = np.concatenate([best_scores, cand_scores])
    order = np.lexsort((all_rows, -all_scores))[:k]
    return all_rows[order], all_scores[order]


def _batched_chunked_search(
    matrix: np.ndarray,
    queries: np.ndarray,
    *,
    k: int,
    exclude_rows: Sequence[int],
    chunk_size: int,
    bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Streams document blocks to score all queries with minimal upcasting."""
    n_docs = len(matrix)
    n_queries = len(queries)
    k_eff = min(k, n_docs - 1)
    q_t = np.ascontiguousarray(queries.T, dtype=np.float32)

    best_rows = np.full((n_queries, k_eff), n_docs, dtype=np.int64)
    best_scores = np.full((n_queries, k_eff), -np.inf, dtype=np.float32)
    exclude_arr = np.asarray(exclude_rows, dtype=np.int64)

    for start in range(0, n_docs, chunk_size):
        end = min(start + chunk_size, n_docs)
        block = matrix[start:end].astype(np.float32)
        sims = block @ q_t
        if bias is not None:
            sims += bias[None, :]
        in_block = np.flatnonzero((exclude_arr >= start) & (exclude_arr < end))
        for qi in in_block:
            sims[exclude_arr[qi] - start, qi] = -np.inf

        block_k = min(k_eff, end - start)
        for qi in range(n_queries):
            col = sims[:, qi]
            local = retrieval.top(col, block_k)
            best_rows[qi], best_scores[qi] = _merge_top_k(
                best_rows[qi],
                best_scores[qi],
                local + start,
                col[local],
                k_eff,
            )
    return best_rows, best_scores


@dataclasses.dataclass
class ChunkedFloat16Index:
    """Exact search over FP16 vectors via chunked FP32 BLAS matmul.

    NumPy does not dispatch FP16 matmul to native BLAS on CPU, so upcasting
    small blocks to FP32 preserves the 2x storage reduction while keeping
    query latency fast and temporary memory bounded.
    """

    vectors: np.ndarray
    chunk_size: int = CHUNK_SIZE

    def search(
        self, vector: np.ndarray, k: int = 10, exclude: int | None = None
    ) -> retrieval.SearchResult:
        """Scores all FP16 document rows against an FP32 query vector."""
        query = np.asarray(vector, dtype=np.float32)
        n_docs = len(self.vectors)
        scores = np.empty(n_docs, dtype=np.float32)
        for start in range(0, n_docs, self.chunk_size):
            end = min(start + self.chunk_size, n_docs)
            block = self.vectors[start:end].astype(np.float32)
            scores[start:end] = block @ query
        if exclude is not None:
            scores[exclude] = -np.inf
            k = min(k, n_docs - 1)
        rows = retrieval.top(scores, k)
        return rows, scores[rows]

    def search_batch(
        self,
        queries: np.ndarray,
        k: int = 10,
        exclude_rows: Sequence[int] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes identical rankings for all queries in streamed blocks."""
        return _batched_chunked_search(
            self.vectors,
            np.asarray(queries, dtype=np.float32),
            k=k,
            exclude_rows=exclude_rows,
            chunk_size=self.chunk_size,
        )


@dataclasses.dataclass
class SQ8Index:
    """Exhaustive inner-product search over uint8 SQ8-encoded vectors."""

    codes: np.ndarray
    quantizer: ScalarQuantizer8
    chunk_size: int = CHUNK_SIZE

    def search(
        self, vector: np.ndarray, k: int = 10, exclude: int | None = None
    ) -> retrieval.SearchResult:
        """Computes approximate cosine scores using query-side scaling."""
        query = np.asarray(vector, dtype=np.float32)
        q_scaled = (self.quantizer.scale * query).astype(np.float32)
        bias = float(np.dot(self.quantizer.vmin, query))
        n_docs = len(self.codes)
        scores = np.empty(n_docs, dtype=np.float32)
        for start in range(0, n_docs, self.chunk_size):
            end = min(start + self.chunk_size, n_docs)
            block = self.codes[start:end].astype(np.float32)
            scores[start:end] = block @ q_scaled + bias
        if exclude is not None:
            scores[exclude] = -np.inf
            k = min(k, n_docs - 1)
        rows = retrieval.top(scores, k)
        return rows, scores[rows]

    def search_batch(
        self,
        queries: np.ndarray,
        k: int = 10,
        exclude_rows: Sequence[int] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes identical SQ8 rankings for all queries in blocks."""
        q_arr = np.asarray(queries, dtype=np.float32)
        q_scaled = q_arr * self.quantizer.scale[None, :]
        bias = q_arr @ self.quantizer.vmin
        return _batched_chunked_search(
            self.codes,
            q_scaled,
            k=k,
            exclude_rows=exclude_rows,
            chunk_size=self.chunk_size,
            bias=bias,
        )


def convert_to_fp16(vectors: np.ndarray) -> np.ndarray:
    """Converts a matrix to float16 in chunks to limit peak memory."""
    out = np.empty(vectors.shape, dtype=np.float16)
    for start in range(0, len(vectors), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(vectors))
        out[start:end] = np.asarray(vectors[start:end], dtype=np.float16)
    return out


def compression_configs() -> Sequence[dict[str, object]]:
    """Returns the ordered list of Iteration 1 vector compression configs."""
    return [
        {
            "name": "orig_768_fp32",
            "method": "original",
            "dim": 768,
            "precision": "fp32",
        },
        {
            "name": "orig_768_fp16",
            "method": "original",
            "dim": 768,
            "precision": "fp16",
        },
        {
            "name": "pca_384_fp32",
            "method": "pca",
            "dim": 384,
            "precision": "fp32",
        },
        {
            "name": "pca_256_fp32",
            "method": "pca",
            "dim": 256,
            "precision": "fp32",
        },
        {
            "name": "pca_128_fp32",
            "method": "pca",
            "dim": 128,
            "precision": "fp32",
        },
        {
            "name": "pca_256_fp16",
            "method": "pca",
            "dim": 256,
            "precision": "fp16",
        },
        {
            "name": "pca_128_fp16",
            "method": "pca",
            "dim": 128,
            "precision": "fp16",
        },
        {
            "name": "sq8_768_int8",
            "method": "sq8",
            "dim": 768,
            "precision": "int8",
        },
        {
            "name": "pca_256_sq8",
            "method": "pca_sq8",
            "dim": 256,
            "precision": "int8",
        },
    ]
