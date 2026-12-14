"""Builds a rated catalog separately from the frozen course experiments."""

import argparse
import csv
import json
import pathlib
import shutil
import tarfile

import numpy as np
import pandas as pd

from samestory import batch
from samestory import catalog
from samestory import dataset
from samestory import neural
from samestory import retrieval
from samestory import run
from samestory import validation

ROOT = pathlib.Path("outputs/live")
MIN_VOTES = 5


def rated(movies: pd.DataFrame, votes: pd.Series) -> pd.DataFrame:
    """Keeps rated movies in their original embedding order."""
    counts = movies.id.map(votes)
    if counts.isna().any():
        raise ValueError("Missing TMDB vote counts")
    keep = movies.vote_average.gt(0) & counts.ge(MIN_VOTES)
    selected = movies.loc[keep].copy()
    selected["votes"] = counts[keep].astype(int)
    return selected


def summaries() -> pd.DataFrame:
    """Links CMU's Wikipedia summaries to TMDB via unique Freebase IDs."""
    links = pd.read_csv(dataset.DATA / "freebase.csv.gz")
    archive = dataset.DATA / "raw/MovieSummaries.tar.gz"
    with tarfile.open(archive) as source:
        metadata = pd.read_csv(
            source.extractfile("MovieSummaries/movie.metadata.tsv"),
            sep="\t",
            quoting=csv.QUOTE_NONE,
            header=None,
            usecols=[0, 1],
            names=["page", "freebase"],
        )
        plots = pd.read_csv(
            source.extractfile("MovieSummaries/plot_summaries.txt"),
            sep="\t",
            quoting=csv.QUOTE_NONE,
            names=["page", "summary"],
        )
    merged = links.merge(metadata, on="freebase").merge(plots, on="page")
    return merged.drop_duplicates("id", keep=False).set_index("id")


def enrich(movies: pd.DataFrame, extra: pd.Series) -> pd.DataFrame:
    """Uses CMU only where the current catalog lacks a longer plot."""
    overview = movies.overview.str.len()
    current = movies["plot"].str.len().gt(overview)
    cmu = movies.id.map(extra).fillna("")
    added = ~current & cmu.str.len().gt(overview)
    result = movies.drop(columns="plot").copy()
    result["origin"] = np.select(
        [current, added], ["wikipedia", "cmu"], default="tmdb"
    )
    plot = movies["plot"].where(current, cmu.where(added, ""))
    result["context"] = plot.map(lambda s: " ".join(s.split()[:90]))
    return result


def prepare(folder: pathlib.Path) -> None:
    """Prepares the rated data files locally without publishing to a network."""
    folder.mkdir(exist_ok=True, parents=True)
    dataset.check(dataset.DATA)
    votes = pd.read_csv(
        dataset.DATA / "raw/tmdb.csv", usecols=["id", "vote_count"]
    )
    votes = votes.drop_duplicates("id", keep="last").set_index("id").vote_count
    films = pd.read_parquet(dataset.DATA / "catalog.parquet")
    keep = rated(films, votes)
    films["words"] = films.overview.map(lambda text: len(text.split()))
    shift = catalog.compare(films, films.loc[keep.index])
    shift["thresholds"] = {
        str(n): int(
            (films.vote_average.gt(0) & films.id.map(votes).ge(n)).sum()
        )
        for n in (1, 5, 10, 25, 50)
    }
    (folder / "selection.json").write_text(json.dumps(shift, indent=2) + "\n")
    del films
    summaries_by_id = summaries()
    movies = enrich(keep, summaries_by_id.summary).reset_index(drop=True)
    names = pd.read_csv(dataset.DATA / "titles.csv.gz", keep_default_na=False)
    names = names[names.id.isin(movies.id)]
    russian = names[names.kind == "ru"].set_index("id").title
    movies["title_ru"] = movies.id.map(russian).fillna("")
    cmu = movies.origin.eq("cmu")
    pages = movies.loc[cmu, "id"].map(summaries_by_id.page)
    movies.loc[cmu, "wikipedia_link"] = (
        "https://en.wikipedia.org/?curid=" + pages.astype(int).astype(str)
    )
    queries = validation.make_queries(
        movies, seed=dataset.SEED, max_df=224, rare_df=11
    )
    # Query text stays short. Only indexed passages receive title and context.
    columns = [
        "id",
        "title",
        "genres",
        "year",
        "overview",
        "poster_path",
        "popularity",
        "vote_average",
        "votes",
        "origin",
        "context",
        "keywords",
        "runtime",
        "original_language",
        "production_countries",
        "wikipedia_link",
        "title_ru",
    ]
    documents = movies[columns].copy()
    documents["synopsis"] = movies.overview
    documents["overview"] = (
        movies.title_ru
        + " "
        + movies.title
        + ". "
        + movies.overview
        + " "
        + movies.context.str.split().str[:55].str.join(" ")
    ).str.strip()
    # Pin the UTF-8 width so the snapshot stays byte-identical across reloads.
    for field in ("title", "genres", "overview", "poster_path", "synopsis"):
        documents[field] = documents[field].astype("string[python]")
    documents.to_parquet(folder / "catalog.parquet", index=False)
    names.to_parquet(folder / "names.parquet", index=False)
    dataset.save_queries(folder, movies, queries)
    manifest = dataset.check(folder)
    manifest["sha256"]["names.parquet"] = dataset.sha256(
        folder / "names.parquet"
    )
    manifest.update(
        version="rated-1",
        min_votes=MIN_VOTES,
        max_df=224,
        rare_df=11,
        plot_sources=movies.origin.value_counts().to_dict(),
        russian_titles=int(movies.title_ru.ne("").sum()),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def build(profile: str = "refit") -> None:
    """Compacts a verified rated corpus for the read-only server."""
    ROOT.mkdir(exist_ok=True, parents=True)
    manifest = dataset.check(dataset.DATA)
    if manifest.get("version") != "rated-1":
        raise ValueError("Expected the rated movie snapshot")
    folder = dataset.DATA
    films = pd.read_parquet(folder / "catalog.parquet")
    if not np.array_equal(films.id, np.load(run.OUTPUT / "ids.npy")):
        raise ValueError("Catalog IDs do not match embeddings")
    if not (films.vote_average.gt(0) & films.votes.ge(MIN_VOTES)).all():
        raise ValueError("Invalid movie ratings")
    if (
        dataset.sha256(folder / "names.parquet")
        != manifest["sha256"]["names.parquet"]
    ):
        raise ValueError("Title index checksum mismatch")
    columns = [
        "id",
        "title",
        "genres",
        "year",
        "synopsis",
        "poster_path",
        "popularity",
        "vote_average",
        "votes",
        "origin",
        "context",
    ]
    movies = films[columns].rename(columns={"synopsis": "overview"})
    movies.to_parquet(ROOT / "movies.parquet", index=False)
    if profile == "rated":
        bundle = pathlib.Path("vectors")
        matrix = bundle / "synopsis.npy"
        pca = bundle / "synopsis_pca.npz"
        adapter = bundle / "synopsis_adapter.npz"
        texts = films.title + " " + films.synopsis + " " + films.context
    elif profile == "refit":
        matrix = batch.COMPRESSED / "pca_256_fp32.npy"
        pca, adapter = batch.PCA, neural.RU_ADAPTER
        texts = films.overview
    else:
        raise ValueError(f"Unknown search profile: {profile}")
    shutil.copyfile(matrix, ROOT / "vectors.npy")
    shutil.copyfile(pca, ROOT / "pca.npz")
    shutil.copyfile(adapter, ROOT / "adapter.npz")
    digest = dataset.sha256(ROOT / "movies.parquet")
    retrieval.BM25.build(texts).save(ROOT / "bm25.npz", digest)
    names = pd.read_parquet(folder / "names.parquet")
    names.to_parquet(ROOT / "names.parquet", index=False)
    report = {
        "films": len(films),
        "profile": profile,
        "min_votes": MIN_VOTES,
        "origins": films.origin.value_counts().to_dict(),
        "russian_titles": int(names.kind.eq("ru").sum()),
        "sha256": {
            name: dataset.sha256(ROOT / name)
            for name in (
                "movies.parquet",
                "vectors.npy",
                "pca.npz",
                "adapter.npz",
                "bm25.npz",
                "names.parquet",
            )
        },
    }
    (ROOT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=pathlib.Path)
    parser.add_argument(
        "--profile", choices=["rated", "refit"], default="refit"
    )
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    else:
        build(args.profile)
