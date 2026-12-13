"""Lexical, vector, and hybrid search over movie plots.

Searches return two arrays of catalog row numbers and scores, ordered by
descending score. Ties favor the smaller row number.
"""

import array
import collections
from collections.abc import Iterable
import dataclasses
import itertools
import pathlib
import string
from typing import Self

import numpy as np

SearchResult = tuple[np.ndarray, np.ndarray]

DELETE_PUNCTUATION = str.maketrans("", "", string.punctuation)


def tokenize(text: str) -> list[str]:
    """Returns lowercase words with ASCII punctuation removed."""
    return text.lower().translate(DELETE_PUNCTUATION).split()


def top(scores: np.ndarray, k: int) -> np.ndarray:
    """Returns up to k highest-scoring rows, breaking ties by row number."""
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= len(scores):
        return np.argsort(-scores, kind="stable")

    cutoff = np.partition(scores, -k)[-k]
    better = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[: k - len(better)]
    order = np.argsort(-scores[better], kind="stable")
    return np.concatenate([better[order], tied])


def postings(
    texts: Iterable[str],
) -> tuple[dict[str, array.array], np.ndarray]:
    """Returns an inverted index and document lengths in tokens."""
    index = collections.defaultdict(lambda: array.array("i"))
    lengths = []
    for row, text in enumerate(texts):
        words = tokenize(text)
        lengths.append(len(words))
        for token, tf in collections.Counter(words).items():
            # Packing (doc_id, tf) pairs avoids a Python tuple per posting.
            index[token].extend((row, tf))
    return index, np.asarray(lengths, dtype=np.float32)


@dataclasses.dataclass
class BM25:
    """Inverted index with precomputed BM25 weights.

    Attributes:
        terms: Maps each word to its term ID.
        offsets: Posting list boundaries in term ID order.
        docs: Catalog row numbers grouped by term ID.
        weights: BM25 contribution of each posting in docs.
        size: Document count, including empty documents.
    """

    terms: dict[str, int]
    offsets: np.ndarray
    docs: np.ndarray
    weights: np.ndarray
    size: int

    @classmethod
    def build(
        cls, texts: Iterable[str], k1: float = 1.5, b: float = 0.75
    ) -> Self:
        """Builds a BM25 index in a single pass over the texts.

        Args:
            texts: Movie overviews in catalog order.
            k1: Term frequency saturation parameter.
            b: Strength of document length normalization.
        """
        index, lengths = postings(texts)
        size = len(lengths)
        terms = {word: i for i, word in enumerate(index)}
        df = np.fromiter((len(p) // 2 for p in index.values()), dtype=np.int64)
        offsets = np.r_[0, df.cumsum()]
        values = np.fromiter(
            itertools.chain.from_iterable(index.values()),
            dtype=np.int32,
            count=2 * offsets[-1],
        )
        docs = values[::2].copy()
        tf = values[1::2].astype(np.float32)
        del index, values

        avgdl = lengths.mean() if len(docs) else 1.0
        norm = k1 * (1 - b + b * lengths / avgdl)
        idf = np.log1p((size - df + 0.5) / (df + 0.5))
        weights = tf * (k1 + 1) / (tf + norm[docs])
        weights *= np.repeat(idf.astype(np.float32), df)
        return cls(terms, offsets, docs, weights, size)

    def search(
        self, text: str, k: int = 10, exclude: int | None = None
    ) -> SearchResult:
        """Returns matching rows and their positive BM25 scores.

        Args:
            text: Query text. Repeated terms count once per occurrence.
            k: Maximum number of results.
            exclude: Catalog row of the source movie to omit.
        """
        scores = np.zeros(self.size, dtype=np.float32)
        for word, count in collections.Counter(tokenize(text)).items():
            i = self.terms.get(word)
            if i is None:
                continue
            part = slice(self.offsets[i], self.offsets[i + 1])
            scores[self.docs[part]] += count * self.weights[part]

        if exclude is not None:
            scores[exclude] = 0
        rows = top(scores, k)
        rows = rows[scores[rows] > 0]
        return rows, scores[rows]

    def save(self, path: pathlib.Path, catalog_sha256: str = "") -> None:
        """Saves the index and optional catalog checksum to an NPZ archive."""
        with path.open("wb") as file:
            np.savez(
                file,
                terms="\n".join(self.terms),
                offsets=self.offsets,
                docs=self.docs,
                weights=self.weights,
                size=self.size,
                catalog_sha256=catalog_sha256,
            )

    @classmethod
    def load(cls, path: pathlib.Path, catalog_sha256: str = "") -> Self:
        """Loads an NPZ index and checks the catalog SHA-256 if supplied.

        Raises:
            ValueError: A requested checksum is missing or does not match.
        """
        with np.load(path, allow_pickle=False) as data:
            if catalog_sha256 and (
                "catalog_sha256" not in data
                or data["catalog_sha256"].item() != catalog_sha256
            ):
                raise ValueError("Rebuild BM25 for this catalog")
            words = data["terms"].item().splitlines()
            terms = {word: i for i, word in enumerate(words)}
            return cls(
                terms,
                data["offsets"],
                data["docs"],
                data["weights"],
                int(data["size"]),
            )


@dataclasses.dataclass
class NumpyIndex:
    """Exact cosine search with NumPy.

    Attributes:
        vectors: Matrix of L2-normalized movie vectors in catalog order.
    """

    vectors: np.ndarray

    def search(
        self, vector: np.ndarray, k: int = 10, exclude: int | None = None
    ) -> SearchResult:
        """Returns catalog rows and their cosine similarities to the query.

        Args:
            vector: L2-normalized query vector.
            k: Maximum number of results.
            exclude: Catalog row of the source movie to omit.
        """
        scores = self.vectors @ vector
        if exclude is not None:
            scores[exclude] = -np.inf
            k = min(k, len(scores) - 1)
        rows = top(scores, k)
        return rows, scores[rows]


class FaissIndex:
    """FAISS reference for checking exact NumPy search.

    Attributes:
        index: FAISS IndexFlatIP with vectors in catalog order.
    """

    # FAISS replaces the SWIG add/search signatures with NumPy wrappers.
    # pylint: disable=no-value-for-parameter

    def __init__(self, vectors: np.ndarray) -> None:
        """Builds an index from a matrix of L2-normalized movie vectors."""
        # On macOS, FAISS and PyTorch can load conflicting copies of libomp.
        import faiss  # pylint: disable=import-outside-toplevel

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(
        self, vector: np.ndarray, k: int = 10, exclude: int | None = None
    ) -> SearchResult:
        """Returns rows and similarities under the same rules as NumpyIndex."""
        size = self.index.ntotal
        if k <= 0 or not size:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        query = vector[None, :]
        depth = min(size, k + 1 + (exclude is not None))
        scores, rows = self.index.search(query, depth)
        # FAISS can return an arbitrary subset of tied rows at the cutoff.
        if depth < size and scores[0, -2] == scores[0, -1]:
            scores, rows = self.index.search(query, size)
        order = np.lexsort((rows[0], -scores[0]))
        if exclude is not None:
            order = order[rows[0, order] != exclude]
        best = order[:k]
        return rows[0, best], scores[0, best]


def rrf(
    lexical: Iterable[int], dense: Iterable[int], k: int = 10
) -> SearchResult:
    """Combines two rankings by reciprocal rank fusion with a constant of 60.

    Args:
        lexical: Row numbers in descending BM25 score order.
        dense: Row numbers in descending cosine similarity order.
        k: Maximum number of results.

    Returns:
        A pair of arrays with row numbers and fused scores.
    """
    scores = collections.defaultdict(float)
    for ranking in (lexical, dense):
        for rank, row in enumerate(ranking, start=1):
            scores[row] += 1 / (60 + rank)
    best = sorted(scores, key=lambda row: (-scores[row], row))[: max(k, 0)]
    return np.asarray(best, dtype=np.int64), np.asarray(
        [scores[row] for row in best]
    )
