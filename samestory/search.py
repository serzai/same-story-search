"""Finds movies by plot description or TMDB ID."""

import argparse
from collections.abc import Callable
import pathlib

import numpy as np
import pandas as pd

from samestory import dataset
from samestory import encode
from samestory import retrieval
from samestory import run


def search(
    encoder: Callable[[list[str]], np.ndarray],
    *,
    text: str | None = None,
    movie_id: int | None = None,
    hybrid: bool = False,
    data: pathlib.Path = dataset.DATA,
    output: pathlib.Path = run.OUTPUT,
) -> pd.DataFrame:
    """Finds up to ten movies for a plot description or a source movie.

    Args:
        encoder: E5 query encoder.
        text: Free text to search for.
        movie_id: Source TMDB ID. Its overview takes precedence over text.
        hybrid: Whether to fuse BM25 and dense rankings using RRF.
        data: Dataset directory.
        output: Directory containing embeddings and the lexical index.

    Returns:
        Movie IDs, titles, years and scores in descending score order.

    Raises:
        ValueError: The movie is missing, the query is blank or data is stale.
    """
    manifest = dataset.check(data)
    columns = ["id", "title", "year"]
    movies = pd.read_parquet(
        data / "catalog.parquet", columns=columns + ["overview"]
    )
    row = None
    if movie_id is not None:
        row = pd.Index(movies.id).get_indexer([movie_id])[0]
        if row < 0:
            raise ValueError(f"No movie with TMDB ID {movie_id}")
        text = movies.overview.iat[row]
    if not text or not text.strip():
        raise ValueError("Enter a plot description")

    query_ids = pd.read_csv(data / "queries.csv", usecols=["query_id"]).query_id
    vectors, _ = run.load_vectors(data, output, movies.id, query_ids)
    index = retrieval.NumpyIndex(vectors)
    query = encoder([f"query: {text}"])[0]
    if hybrid:
        lexical = retrieval.BM25.load(
            output / "bm25.npz", manifest["sha256"]["catalog.parquet"]
        )
        rows, scores = run.hybrid_search(lexical, index, text, query, row)
    else:
        rows, scores = index.search(query, exclude=row)
    return movies.iloc[rows][columns].assign(score=scores)


def main() -> None:
    """Prints the ranked movies for one command-line query."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("text", nargs="?", help="Plot description")
    source.add_argument("--id", type=int, help="Source movie TMDB ID")
    parser.add_argument(
        "--hybrid", action="store_true", help="Add BM25 for English queries"
    )
    args = parser.parse_args()
    model = dataset.DATA / "e5"
    encoder = encode.Encoder("cpu", model if model.is_dir() else encode.MODEL)
    try:
        results = search(
            encoder, text=args.text, movie_id=args.id, hybrid=args.hybrid
        )
    except ValueError as error:
        parser.error(str(error))
    print(results.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
