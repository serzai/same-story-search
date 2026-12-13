"""Builds the TMDB catalog and measures distribution shifts after cleaning."""

import collections
import json
import pathlib
import re

import numpy as np
import numpy.typing as npt
import pandas as pd

AS_OF = "2026-12-13"
MIN_WORDS = 15
FIELDS = [
    "id",
    "title",
    "overview",
    "genres",
    "keywords",
    "original_language",
    "poster_path",
    "runtime",
    "vote_average",
    "popularity",
    "production_countries",
]


def ks_distance(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Returns the maximum gap between the two empirical CDFs."""
    x, y = np.sort(x), np.sort(y)
    points = np.union1d(x, y)
    fx = np.searchsorted(x, points, side="right") / len(x)
    fy = np.searchsorted(y, points, side="right") / len(y)
    return float(np.max(np.abs(fx - fy)))


def js_divergence(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Computes Jensen-Shannon divergence in bits from aligned label counts."""
    p = np.array(x) / np.sum(x)
    q = np.array(y) / np.sum(y)
    m = (p + q) / 2
    result = 0.0
    for dist in (p, q):
        i = dist > 0
        result += np.sum(dist[i] * np.log2(dist[i] / m[i])) / 2
    return float(result)


def numeric_shift(before: pd.Series, after: pd.Series) -> dict[str, object]:
    """Compares quantiles and variance and computes the KS distance."""
    x = before.dropna().to_numpy(dtype=float)
    y = after.dropna().to_numpy(dtype=float)

    def summary(values):
        if values.size == 0:
            return {"n": 0}
        q10, median, q90 = np.quantile(values, [0.1, 0.5, 0.9])
        return {
            "n": len(values),
            "q10": q10,
            "median": median,
            "q90": q90,
            "variance": values.var(),
        }

    return {
        "before": summary(x),
        "after": summary(y),
        "ks": ks_distance(x, y) if len(x) and len(y) else None,
    }


def category_shift(before: pd.Series, after: pd.Series) -> dict[str, object]:
    """Compares label frequencies in two columns of comma-separated tags."""

    def counts(values):
        return collections.Counter(
            tag.strip()
            for row in values
            for tag in row.split(",")
            if tag.strip()
        )

    x, y = counts(before), counts(after)
    labels = sorted(x.keys() | y.keys())
    js = (
        js_divergence([x[k] for k in labels], [y[k] for k in labels])
        if x and y
        else None
    )
    return {"before": x, "after": y, "js_bits": js}


def compare(raw: pd.DataFrame, catalog: pd.DataFrame) -> dict[str, object]:
    """Compares movie attributes before and after cleaning.

    Runtime statistics exclude movies of unknown duration. Popularity has
    a long right tail, so its statistics use log(1 + x).
    """
    numeric = {}
    for key in ["year", "runtime", "popularity", "vote_average", "words"]:
        x, y = raw[key], catalog[key]
        if key == "runtime":
            x, y = x[x > 0], y[y > 0]
        if key == "popularity":
            x, y = np.log1p(x), np.log1p(y)
        numeric[key] = numeric_shift(x, y)
    categories = {
        key: category_shift(raw[key], catalog[key])
        for key in ["genres", "production_countries", "original_language"]
    }
    return {"numeric": numeric, "categories": categories}


def normalize(text: str) -> str:
    """Folds case and strips punctuation to match duplicate overviews."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def select_movies(raw: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    """Selects movies with a genre and a unique overview of sufficient length.

    Args:
        raw: TMDB records with duplicate IDs removed.
        counts: Row counts for each cleaning step, updated in place.

    Returns:
        Movies in ascending TMDB ID order with a fresh zero-based index.
    """
    valid = (
        (raw.status == "Released")
        & raw.adult.str.lower().eq("false")
        & (raw.release_date <= AS_OF)
        & raw.title.str.strip().ne("")
        & (raw.words > 0)
    )
    counts["eligible"] = int(valid.sum())
    valid &= raw.genres.str.strip().ne("") & (raw.words >= MIN_WORDS)
    films = raw.loc[valid, FIELDS + ["year", "words"]].copy()
    counts["before_text_dedup"] = len(films)

    # Prefer feature films, then shorts with a known runtime.
    films["priority"] = np.select(
        [films.runtime >= 60, films.runtime > 0], [0, 1], default=2
    )
    films = films.sort_values(["priority", "id"])
    duplicate = films.overview.map(normalize).duplicated()
    return films.loc[~duplicate].sort_values("id").reset_index(drop=True)


def load_plots(path: pathlib.Path) -> pd.DataFrame:
    """Keeps the longest plot and its source link for each TMDB ID."""
    plots = pd.read_csv(path, usecols=["tmdb_id", "plot", "wikipedia_link"])
    plots = plots.dropna(subset=["tmdb_id", "plot"])
    plots = plots.rename(columns={"tmdb_id": "id"})
    plots["id"] = plots.id.astype("int64")
    plots["length"] = plots["plot"].str.len()
    plots = plots.sort_values("length", ascending=False, kind="stable")
    return plots.drop_duplicates("id")[["id", "plot", "wikipedia_link"]]


def load_movies(path: pathlib.Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Reads the latest row for each TMDB ID from the source CSV.

    Returns:
        The movies and the row counts before and after deduplication.
    """
    raw = pd.read_csv(
        path,
        usecols=FIELDS + ["release_date", "adult", "status"],
        keep_default_na=False,
        dtype={"adult": "string[pyarrow]"},
        dtype_backend="pyarrow",
    )
    counts = {"raw": len(raw)}
    raw = raw.drop_duplicates("id", keep="last").copy()
    counts["unique_ids"] = len(raw)
    raw["release_date"] = pd.to_datetime(
        raw.release_date, format="%Y-%m-%d", errors="coerce"
    )
    raw["year"] = raw.release_date.dt.year
    raw["words"] = raw.overview.map(lambda text: len(text.split()))
    for key in ["runtime", "popularity", "vote_average"]:
        raw[key] = pd.to_numeric(raw[key], errors="coerce")
    raw["runtime"] = raw.runtime.astype(float).fillna(0).astype(int)
    return raw, counts


def build_catalog(
    tmdb: pathlib.Path,
    plots: pathlib.Path,
    output: pathlib.Path,
    report: pathlib.Path,
) -> None:
    """Writes the movie catalog and a report on the effects of cleaning.

    Args:
        tmdb: Source CSV of TMDB movie records.
        plots: CSV of Wikipedia plots and article links.
        output: Parquet destination. Missing plots are stored as empty strings.
        report: JSON destination for row counts and distribution shifts.
    """
    raw, counts = load_movies(tmdb)
    catalog = select_movies(raw, counts)
    stats = compare(raw, catalog)
    del raw

    catalog = catalog.merge(
        load_plots(plots), how="left", on="id", validate="one_to_one"
    )
    catalog["plot"] = catalog["plot"].fillna("")
    catalog["wikipedia_link"] = catalog.wikipedia_link.fillna("")
    catalog["year"] = catalog.year.astype(int)
    counts["catalog"] = len(catalog)
    counts["with_plot"] = int(catalog["plot"].ne("").sum())
    counts["long_plot"] = int(
        catalog["plot"].map(lambda text: len(text.split()) >= 300).sum()
    )
    counts["feature_length"] = int((catalog.runtime >= 60).sum())
    counts["unknown_runtime"] = int((catalog.runtime == 0).sum())
    counts["since_2025"] = int((catalog.year >= 2025).sum())
    output.parent.mkdir(exist_ok=True, parents=True)
    report.parent.mkdir(exist_ok=True, parents=True)
    catalog[FIELDS + ["year", "plot", "wikipedia_link"]].to_parquet(
        output, index=False
    )
    stats["counts"] = counts
    report.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
