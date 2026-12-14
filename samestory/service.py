"""Single-worker FastAPI app serving the same retrieval stages as the study."""

from collections.abc import Callable
import contextlib
import dataclasses
import json
import threading
import time
from typing import Literal
from typing import Self

import fastapi
from fastapi import staticfiles
import numpy as np
import pandas as pd

from samestory import ann
from samestory import batch
from samestory import cascade
from samestory import compression
from samestory import dataset
from samestory import live
from samestory import neural
from samestory import posters
from samestory import retrieval
from samestory import titles

Mode = Literal["bm25", "dense", "hybrid", "final"]


def _split(text: str) -> list[str]:
    return [genre.strip() for genre in text.split(",") if genre.strip()]


def _mostly_russian(text: str) -> bool:
    """Uses the Russian alphabet as a routing heuristic for mixed queries."""
    russian = sum("а" <= c <= "я" or c == "ё" for c in text.lower())
    return 2 * russian > sum(c.isalpha() for c in text)


class Catalog:
    """Resolves external movie IDs and names to the common index row order."""

    def __init__(
        self, movies: pd.DataFrame, names: pd.DataFrame | None = None
    ) -> None:
        """Indexes titles once, preserving catalog order."""
        self.movies = movies.reset_index(drop=True)
        self.ids = pd.Index(movies.id)
        self.titles = titles.Titles(self.movies, names)
        self.support = None
        if "votes" in movies:
            counts = movies.votes.to_numpy(dtype=float)
            self.support = np.log1p(counts.clip(0, 5000)) / np.log1p(5000)
        self.genres = sorted(
            {name for text in movies.genres.unique() for name in _split(text)}
        )

    def row(self, movie_id: int) -> int:
        """Looks up the catalog row of an existing movie."""
        if movie_id not in self.ids:
            raise fastapi.HTTPException(
                404, "В каталоге нет фильма с таким ID."
            )
        return int(self.ids.get_loc(movie_id))

    def movie(self, row: int) -> dict:
        """Returns compact movie metadata without ranking or supervision."""
        movie = self.movies.iloc[row]
        return {
            "id": int(movie.id),
            "title": movie.title,
            "title_ru": self.titles.russian.get(row),
            "rating": float(movie.vote_average)
            if self.support is not None
            else None,
            "votes": int(movie.votes) if self.support is not None else None,
            "year": int(movie.year),
            "genres": _split(movie.genres),
            "poster_path": posters.valid_path(movie.poster_path),
        }

    def passage(self, row: int) -> str:
        """Adds title variants and fills short overviews with plot context."""
        overview = self.movies.overview.iat[row]
        if self.support is None:
            return overview
        title = self.movies.title.iat[row]
        russian = self.titles.russian.get(row, "")
        if len(overview) < 180:
            context = self.movies.context.iat[row]
            overview += " " + " ".join(context.split()[:30])
        return f"{russian} {title}. {overview}".strip()

    def suggest(self, text: str) -> list[dict]:
        """Prioritizes exact titles, then the most popular substring matches."""
        text = text.strip().lower()
        if not text:
            return []
        best = self.titles.find(text, suggest=True)
        if text.isdecimal() and int(text) in self.ids:
            row = self.row(int(text))
            best = [row] + [i for i in best if i != row]
        return [self.movie(i) for i in best[:6]]


@dataclasses.dataclass
class Engine:
    """Read-only catalog, retrieval indexes and two CPU models.

    Attributes:
        catalog: Movie metadata in index order.
        lexical: BM25 postings for English overview text.
        index: Exact rated-catalog search or the original offline IVF.
        pca: PCA projection fitted on document vectors only.
        encode: E5 query encoder.
        rerank: Pairwise cross-encoder scoring a single shortlist.
        ru_adapter: Optional alignment for Russian text in smart search.
    """

    catalog: Catalog
    lexical: retrieval.BM25
    index: retrieval.NumpyIndex | ann.FaissSearch
    pca: compression.PCAProjector
    encode: neural.QueryEncoder
    rerank: neural.Reranker
    ru_adapter: neural.RussianAdapter | None = None

    @classmethod
    def original(cls) -> Self:
        """Restores the original 518k RRF benchmark without title routing."""
        manifest = dataset.check(dataset.DATA)
        movies = pd.read_parquet(
            dataset.DATA / "catalog.parquet",
            columns=[
                "id",
                "title",
                "genres",
                "year",
                "overview",
                "poster_path",
                "popularity",
            ],
            dtype_backend="pyarrow",
        )
        if not np.array_equal(movies.id, np.load("outputs/ids.npy")):
            raise ValueError("Original embedding IDs do not match catalog")
        lexical = retrieval.BM25.load(
            live.ROOT.parent / "bm25.npz", manifest["sha256"]["catalog.parquet"]
        )
        return cls(
            Catalog(movies),
            lexical,
            ann.load_index(),
            compression.PCAProjector.load(batch.PCA),
            neural.QueryEncoder(),
            neural.Reranker(threads=3),
        )

    @classmethod
    def load(cls) -> Self:
        """Loads local artifacts without network access or importing torch."""
        root = live.ROOT
        manifest = json.loads((root / "manifest.json").read_text())
        for name, digest in manifest["sha256"].items():
            if dataset.sha256(root / name) != digest:
                raise ValueError(f"Checksum mismatch: {name}")
        movies = pd.read_parquet(
            root / "movies.parquet", dtype_backend="pyarrow"
        )
        names = pd.read_parquet(root / "names.parquet")
        lexical = retrieval.BM25.load(
            root / "bm25.npz", manifest["sha256"]["movies.parquet"]
        )
        vectors = np.load(root / "vectors.npy", mmap_mode="r")
        if vectors.shape != (len(movies), 256) or lexical.size != len(movies):
            raise ValueError("Invalid live index dimensions")
        return cls(
            Catalog(movies, names),
            lexical,
            retrieval.NumpyIndex(vectors),
            compression.PCAProjector.load(root / "pca.npz"),
            neural.QueryEncoder(),
            neural.Reranker(threads=3),
            neural.RussianAdapter(root / "adapter.npz"),
        )

    def _candidates(
        self, vector: np.ndarray, row: int | None, russian: bool
    ) -> retrieval.SearchResult:
        """Keeps both projections and caps the influence of vote volume."""
        vectors = self.index.vectors
        scores = vectors @ vector
        if russian and self.ru_adapter:
            scores = np.maximum(scores, vectors @ self.ru_adapter(vector))
        scores += 0.15 * self.catalog.support
        if row is not None:
            scores[row] = -np.inf
        depth = min(cascade.PAIRS, len(scores) - int(row is not None))
        rows = retrieval.top(scores, depth)
        return rows, scores[rows]

    def _retrieve(
        self, text: str, vector: np.ndarray | None, row: int | None, mode: Mode
    ) -> retrieval.SearchResult:
        if mode == "bm25":
            return self.lexical.search(text, 10, row)
        if mode == "dense":
            return self.index.search(vector, 10, row)
        neighbors, _ = self.index.search(vector, cascade.CANDIDATES, row)
        words, _ = self.lexical.search(text, cascade.CANDIDATES, row)
        return cascade.fuse(words, neighbors)

    def search(
        self,
        text: str,
        movie_id: int | None,
        mode: Mode,
        different_genre: bool,
        exclude_genre: str | None,
        prefer_recent: bool = False,
        plot_only: bool = False,
    ) -> dict:
        """Searches a text or a movie, returning separate model and index times.

        A supplied text overrides the source overview. An explicit genre
        overrides the source genres. Self matches are always removed.
        """
        start = time.perf_counter()
        films = self.catalog.movies
        row = self.catalog.row(movie_id) if movie_id is not None else None
        query = text.strip()
        hits = []
        if (
            mode == "final"
            and row is None
            and not plot_only
            and not different_genre
        ):
            similar = titles.SIMILAR.fullmatch(titles.normalize(query))
            name = similar[1] if similar else query
            hits = self.catalog.titles.find(
                name, recent=prefer_recent and not similar
            )
            if similar and hits:
                row, query, hits = hits[0], "", []
        text = query or (films.overview.iat[row] if row is not None else "")
        if not text:
            raise fastapi.HTTPException(
                422, "Опишите сюжет или выберите фильм."
            )
        if exclude_genre and exclude_genre not in self.catalog.genres:
            raise fastapi.HTTPException(422, "Выберите жанр из списка.")
        source = exclude_genre or (
            films.genres.iat[row] if row is not None else ""
        )
        penalize = mode == "final" and different_genre and bool(source)
        before = time.perf_counter()
        vector = None
        if not hits and mode != "bm25":
            vector = self.pca.transform(self.encode(text)[None, :], 256)[0]
        encoded = time.perf_counter()
        russian = _mostly_russian(query)
        rated = self.catalog.support is not None
        if hits:
            rows, scores = np.asarray(hits), np.ones(len(hits))
        elif mode == "final" and rated and (russian or row is not None):
            rows, scores = self._candidates(vector, row, russian)
        elif mode == "final" and self.ru_adapter and russian:
            # English BM25 postings rarely match a Russian plot description.
            rows, scores = self.index.search(
                self.ru_adapter(vector), cascade.PAIRS, row
            )
        else:
            rows, scores = self._retrieve(text, vector, row, mode)
        retrieved = time.perf_counter()
        if mode == "final" and len(rows) and not hits:
            rows = rows[: cascade.PAIRS]
            docs = [self.catalog.passage(i) for i in rows]
            logits = self.rerank(text, docs)
            overlap = cascade.overlaps(source, films.genres.iloc[rows])
            rows, scores = cascade.rerank(
                rows,
                logits,
                overlap,
                cascade.PENALTY if penalize else 0,
                support=self.catalog.support[rows] if rated else None,
                years=films.year.iloc[rows].to_numpy()
                if prefer_recent
                else None,
            )
        finished = time.perf_counter()
        results = [
            dict(
                self.catalog.movie(i),
                overview=films.overview.iat[i],
                score=None if hits else float(score),
            )
            for i, score in zip(rows[:10], scores[:10], strict=True)
        ]
        return {
            "results": results,
            "by_title": bool(hits),
            "source": self.catalog.movie(row) if row is not None else None,
            "mode": mode,
            "penalty_applied": penalize,
            "timing": {
                "encode_ms": (encoded - before) * 1000
                if vector is not None
                else 0,
                "search_ms": (retrieved - encoded + before - start) * 1000,
                "rerank_ms": (finished - retrieved) * 1000
                if mode == "final" and not hits
                else 0,
                "total_ms": (time.perf_counter() - start) * 1000,
            },
        }


def create_app(load: Callable[[], Engine] = Engine.load) -> fastapi.FastAPI:
    """Creates an app with one engine and bounded CPU inference concurrency."""
    lock = threading.Lock()

    @contextlib.asynccontextmanager
    async def lifespan(app):
        app.state.engine = load()
        yield
        del app.state.engine

    app = fastapi.FastAPI(title="SameStory", lifespan=lifespan)

    @app.get("/api/genres")
    def genres() -> dict:
        return {"genres": app.state.engine.catalog.genres}

    @app.get("/api/suggest")
    def suggest(q: str = fastapi.Query(max_length=100)) -> dict:
        return {"movies": app.state.engine.catalog.suggest(q)}

    @app.get("/api/posters/{movie_id}.jpg", response_class=fastapi.Response)
    def poster(movie_id: int) -> fastapi.Response:
        catalog = app.state.engine.catalog
        row = catalog.row(movie_id)
        path = posters.valid_path(catalog.movies.poster_path.iat[row])
        if not path:
            raise fastapi.HTTPException(404, "Poster not found")
        return fastapi.Response(
            posters.fetch(path),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/search")
    def search(
        q: str = fastapi.Query("", max_length=2000),
        movie_id: int | None = fastapi.Query(None, gt=0),
        mode: Mode = "final",
        different_genre: bool = False,
        exclude_genre: str | None = None,
        prefer_recent: bool = False,
        plot_only: bool = False,
    ) -> dict:
        with lock:
            return app.state.engine.search(
                q,
                movie_id,
                mode,
                different_genre,
                exclude_genre,
                prefer_recent,
                plot_only,
            )

    app.mount("/", staticfiles.StaticFiles(directory="web", html=True))
    return app


app = create_app()
