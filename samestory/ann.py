"""Spherical IVF-Flat and FAISS indexes over unit-length document vectors."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import TYPE_CHECKING
from typing import Self

import numpy as np

from samestory import compression
from samestory import retrieval

if TYPE_CHECKING:
    import faiss

DIRECTORY = pathlib.Path("outputs/iteration2/ann")
SELECTED = DIRECTORY / "selected.faiss"
SEED = 20260605
BLOCK = 8192


def _assign(vectors: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Assigns unit vectors to their nearest centroid in bounded memory."""
    labels = np.empty(len(vectors), dtype=np.int32)
    for start in range(0, len(vectors), BLOCK):
        chunk = vectors[start : start + BLOCK]
        labels[start : start + BLOCK] = (chunk @ centers.T).argmax(axis=1)
    return labels


def train_centers(
    vectors: np.ndarray, nlist: int, iterations: int = 12
) -> np.ndarray:
    """Fits spherical k-means on a seeded sample of up to 64 movies per cell."""
    if not 1 <= nlist <= len(vectors):
        raise ValueError("nlist must fit the catalog")
    rng = np.random.default_rng(SEED)
    sample = vectors[
        rng.choice(len(vectors), min(64 * nlist, len(vectors)), replace=False)
    ]
    centers = sample[:nlist].copy()
    for _ in range(iterations):
        labels = _assign(sample, centers)
        sums = np.zeros_like(centers)
        np.add.at(sums, labels, sample)
        # Keep the previous centroid when a cell receives no documents.
        active = np.any(sums, axis=1)
        centers[active] = compression.l2_normalize(sums[active])
    return centers


def _rank(
    rows: np.ndarray, scores: np.ndarray, k: int
) -> retrieval.SearchResult:
    """Selects top k scores, favoring lower catalog rows at the boundary."""
    if k <= 0 or not len(rows):
        return rows[:0], scores[:0]
    if len(rows) > k:
        cutoff = np.partition(scores, -k)[-k]
        higher = np.flatnonzero(scores > cutoff)
        tied = np.flatnonzero(scores == cutoff)
        order = np.argsort(rows[tied])[: k - len(higher)]
        selected = np.concatenate((higher, tied[order]))
        rows, scores = rows[selected], scores[selected]
    order = np.lexsort((rows, -scores))
    return rows[order], scores[order]


@dataclasses.dataclass
class IVFFlat:
    """Inverted lists stored as contiguous slices of an exact vector matrix.

    Attributes:
        centers: Unit centroids ordered by cell number.
        offsets: Boundaries of each cell in rows and vectors.
        rows: Catalog row for each stored vector.
        vectors: Original vectors grouped by cell.
        nprobe: Number of nearest cells to visit.
    """

    centers: np.ndarray
    offsets: np.ndarray
    rows: np.ndarray
    vectors: np.ndarray
    nprobe: int = 1

    @classmethod
    def build(cls, vectors: np.ndarray, centers: np.ndarray) -> Self:
        """Assigns movies once and stores each inverted list in row order."""
        labels = _assign(vectors, centers)
        counts = np.bincount(labels, minlength=len(centers))
        offsets = np.r_[0, counts.cumsum()]
        rows = np.argsort(labels, kind="stable").astype(np.int32)
        return cls(centers, offsets, rows, vectors[rows])

    def search(
        self, vector: np.ndarray, k: int = 10, exclude: int | None = None
    ) -> retrieval.SearchResult:
        """Scores only the nearest nprobe cells, excluding the source movie."""
        if not 1 <= self.nprobe <= len(self.centers):
            raise ValueError("nprobe must be between 1 and nlist")
        cells = retrieval.top(self.centers @ vector, self.nprobe)
        rows, scores = [], []
        for cell in cells:
            block = slice(self.offsets[cell], self.offsets[cell + 1])
            rows.append(self.rows[block])
            scores.append(self.vectors[block] @ vector)
        candidates = np.concatenate(rows)
        values = np.concatenate(scores)
        if exclude is not None:
            keep = candidates != exclude
            candidates, values = candidates[keep], values[keep]
        return _rank(candidates, values, k)

    def save(self, path: pathlib.Path) -> None:
        """Stores the index without an object array or pickle."""
        np.savez(
            path,
            centers=self.centers,
            offsets=self.offsets,
            rows=self.rows,
            vectors=self.vectors,
            nprobe=self.nprobe,
        )

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Loads a saved inverted file from disk."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                data["centers"],
                data["offsets"],
                data["rows"],
                data["vectors"],
                int(data["nprobe"]),
            )


def _add_sq8(
    index: faiss.IndexIVFScalarQuantizer,
    vectors: np.ndarray,
    centers: np.ndarray,
) -> None:
    """Adds the actual iteration 1 affine codes to a non-residual IVF file."""
    import faiss  # pylint: disable=import-outside-toplevel

    scalar = compression.ScalarQuantizer8.fit(vectors)
    # FAISS reconstructs bin centers at min + (code + 0.5) * range / 255.
    # Shift the origin so every code decodes to the iteration 1 value.
    bounds = np.r_[scalar.vmin - 0.5 * scalar.scale, scalar.scale * 255]
    faiss.copy_array_to_vector(bounds, index.sq.trained)
    index.is_trained = True
    labels = _assign(vectors, centers).astype("<u4")
    # The standalone IVF code starts with a little-endian list number.
    size = index.sa_code_size()
    prefix = size - index.code_size
    cells = labels.view(np.uint8).reshape(len(labels), 4)[:, :prefix]
    for start in range(0, len(vectors), BLOCK):
        block = slice(start, start + BLOCK)
        codes = np.empty((len(vectors[block]), size), dtype=np.uint8)
        codes[:, :prefix] = cells[block]
        codes[:, prefix:] = scalar.encode(vectors[block])
        rows = np.arange(start, start + len(codes), dtype=np.int64)
        index.add_sa_codes(codes, rows)


def faiss_ivf(
    vectors: np.ndarray,
    centers: np.ndarray,
    *,
    m: int = 0,
    scalar: bool = False,
) -> faiss.Index:
    """Builds FAISS IVF with the same coarse partition as the NumPy version.

    Args:
        vectors: Normalized float32 vectors in catalog order.
        centers: Shared spherical k-means centroids.
        m: Number of 8-bit residual subquantizers, or zero to disable PQ.
        scalar: If true, store per-coordinate 8-bit scalar codes instead.

    Returns:
        A trained, populated IVF index scored by inner product.
    """
    import faiss  # pylint: disable=import-outside-toplevel

    dim = vectors.shape[1]
    coarse = faiss.IndexFlatIP(dim)
    coarse.add(centers)
    args = (coarse, dim, len(centers))
    if m:
        index = faiss.IndexIVFPQ(*args, m, 8, faiss.METRIC_INNER_PRODUCT)
        index.pq.cp.seed = SEED
        index.pq.cp.niter = 10
    elif scalar:
        index = faiss.IndexIVFScalarQuantizer(
            *args,
            faiss.ScalarQuantizer.QT_8bit,
            faiss.METRIC_INNER_PRODUCT,
            False,
        )
        _add_sq8(index, vectors, centers)
        return index
    else:
        index = faiss.IndexIVFFlat(*args, faiss.METRIC_INNER_PRODUCT)
    if not index.is_trained:
        rng = np.random.default_rng(SEED)
        sample = rng.choice(
            len(vectors), min(16384, len(vectors)), replace=False
        )
        index.train(vectors[sample])
    index.add(vectors)
    return index


@dataclasses.dataclass
class FaissSearch:
    """Single-query adapter for native FAISS and optional exact rescoring.

    Attributes:
        index: Native FAISS index using inner products.
        vectors: Exact vectors used to rerank a compressed shortlist.
        shortlist: Number of candidates before exact rescoring.
    """

    index: faiss.Index
    vectors: np.ndarray | None = None
    shortlist: int = 0

    def search(
        self, vector: np.ndarray, k: int = 10, exclude: int | None = None
    ) -> retrieval.SearchResult:
        """Returns valid catalog rows in descending score order."""
        if k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        depth = max(self.shortlist, k)
        # A deeper HNSW request can change the visited nodes. Resolve ties
        # only within its result pool. Flat and IVF use a fixed search space.
        graph = hasattr(self.index, "hnsw")
        count = depth + int(exclude is not None) + int(not graph)
        while True:
            scores, rows = self.index.search(vector[None, :], count)
            valid = rows[0] >= 0
            if exclude is not None:
                valid &= rows[0] != exclude
            candidates, values = rows[0, valid], scores[0, valid]
            if (
                graph
                or len(candidates) <= depth
                or values[depth - 1] > values[-1]
                or rows[0, -1] < 0
                or count >= self.index.ntotal
            ):
                break
            count = min(count * 2, self.index.ntotal)
        # FAISS may emit equal scores in reverse row order.
        order = np.lexsort((candidates, -values))
        if self.vectors is None:
            return candidates[order[:k]], values[order[:k]]
        candidates = candidates[order[:depth]]
        return _rank(candidates, self.vectors[candidates] @ vector, k)


def save_index(index: faiss.Index, path: pathlib.Path = SELECTED) -> None:
    """Serializes the native FAISS index together with its search settings."""
    import faiss  # pylint: disable=import-outside-toplevel

    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: pathlib.Path = SELECTED) -> FaissSearch:
    """Opens the selected ANN index for serving or batch retrieval."""
    import faiss  # pylint: disable=import-outside-toplevel

    return FaissSearch(faiss.read_index(str(path)))
