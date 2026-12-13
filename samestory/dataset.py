"""Builds the iteration 0 dataset using TMDB IDs as foreign keys."""

import hashlib
import json
import pathlib

import pandas as pd

from samestory import catalog as movie_catalog
from samestory import validation

FILES = ("catalog.parquet", "queries.csv", "qrels.csv")
DATA = pathlib.Path("data")
REPORTS = pathlib.Path("reports")
SEED = 20260605


def sha256(path: pathlib.Path) -> str:
    """Returns the file's SHA-256 digest as a hexadecimal string."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check(folder: pathlib.Path) -> dict[str, object]:
    """Checks the catalog, queries, and relevance labels against the manifest.

    Returns:
        The manifest after all three files pass verification.

    Raises:
        ValueError: A file's checksum differs from its manifest entry.
    """
    manifest = json.loads((folder / "manifest.json").read_text())
    for name in FILES:
        if sha256(folder / name) != manifest["sha256"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
    return manifest


def save_queries(
    folder: pathlib.Path,
    catalog: pd.DataFrame,
    queries: dict[int, dict[int, int]],
) -> None:
    """Writes queries and relevance labels keyed by TMDB ID, plus a manifest.

    Args:
        folder: Directory containing the source catalog.parquet.
        catalog: Movies in the same order as in the Parquet file.
        queries: Maps each query row to candidate rows and their grades.
    """
    ids = catalog.id.to_numpy()
    source = catalog.iloc[list(queries)][["id", "overview"]]
    source.rename(columns={"id": "query_id"}).to_csv(
        folder / "queries.csv", index=False
    )
    pairs = [
        (ids[q], ids[row], grade)
        for q, grades in queries.items()
        for row, grade in sorted(grades.items())
    ]
    pd.DataFrame(pairs, columns=["query_id", "id", "grade"]).to_csv(
        folder / "qrels.csv", index=False
    )
    manifest = {
        "seed": SEED,
        "documents": len(catalog),
        "queries": len(source),
        "positive_pairs": len(pairs),
        "sha256": {name: sha256(folder / name) for name in FILES},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def prepare(folder: pathlib.Path = DATA) -> None:
    """Generates relevance labels and verifies the saved dataset.

    Raises:
        ValueError: The catalog is too small, IDs are duplicated or unordered,
            too few queries qualify, or a checksum fails to match.
    """
    columns = ["id", "overview", "genres", "keywords"]
    catalog = pd.read_parquet(folder / FILES[0], columns=columns)
    if (
        len(catalog) < 500_000
        or not catalog.id.is_unique
        or not catalog.id.is_monotonic_increasing
    ):
        raise ValueError(
            "Expected at least 500,000 unique movies in TMDB id order"
        )
    queries = validation.make_queries(catalog, seed=SEED)
    save_queries(folder, catalog, queries)
    print(check(folder))


if __name__ == "__main__":
    movie_catalog.build_catalog(
        DATA / "raw/tmdb.csv",
        DATA / "raw/plots.csv",
        DATA / FILES[0],
        REPORTS / "catalog.json",
    )
    prepare()
