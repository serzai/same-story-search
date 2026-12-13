"""Builds relevance labels from TMDB keywords withheld from retrieval."""

import collections
import math

import numpy as np
import pandas as pd


def tags(text: str) -> set[str]:
    """Returns the unique case-folded tags in a comma-separated TMDB field."""
    return {tag.strip().casefold() for tag in text.split(",") if tag.strip()}


def keyword_index(keywords: np.ndarray, max_df: int) -> dict[str, list[int]]:
    """Indexes tags appearing in 2 to max_df films, inclusive."""
    postings = collections.defaultdict(list)
    for row, text in enumerate(keywords):
        for tag in tags(text):
            postings[tag].append(row)
    return {
        tag: rows for tag, rows in postings.items() if 2 <= len(rows) <= max_df
    }


def shared_keywords(
    keys: list[str], postings: dict[str, list[int]]
) -> dict[int, list[str]]:
    """Groups tags shared with the query by candidate row number."""
    shared = collections.defaultdict(list)
    for key in keys:
        for row in postings[key]:
            shared[row].append(key)
    return shared


def judge(
    query: int,
    keywords: np.ndarray,
    genres: np.ndarray,
    postings: dict[str, list[int]],
    rare_df: int,
) -> dict[int, int]:
    """Grades candidates that share no genres with the query film.

    Two or more shared tags earn grade 2 if they cover at least half the
    total IDF weight of the indexed query tags. Otherwise they earn grade 1.
    A single shared tag earns grade 1 only if it occurs in at most rare_df
    films.

    Args:
        query: Row number of the query film.
        keywords: Keyword strings in catalog order.
        genres: Genre strings in catalog order.
        postings: Row numbers for each indexed tag.
        rare_df: Maximum document frequency for a rare tag.

    Returns:
        Positive grades by candidate row number. Missing pairs score zero.
    """
    source = tags(genres[query])
    keys = sorted(tags(keywords[query]).intersection(postings))
    if not source or len(keys) < 2:
        return {}

    weight = {key: math.log(len(genres) / len(postings[key])) for key in keys}
    threshold = sum(weight.values()) / 2

    grades = {}
    for row, common in shared_keywords(keys, postings).items():
        if len(common) == 1 and len(postings[common[0]]) > rare_df:
            continue
        target = tags(genres[row])
        if not target or source & target:
            continue
        coverage = sum(weight[key] for key in common)
        grades[row] = 2 if len(common) >= 2 and coverage >= threshold else 1
    return grades


def make_queries(
    catalog: pd.DataFrame,
    count: int = 1000,
    seed: int = 20260605,
    *,
    max_df: int = 1000,
    rare_df: int = 50,
) -> dict[int, dict[int, int]]:
    """Samples query films and builds relevance labels from their metadata.

    Each query has at least two positive matches, including one with grade 2.
    Use only the query film's overview for retrieval.

    Lower max_df and rare_df for smaller samples. The defaults correspond
    to roughly 0.2% and 0.01% of the full catalog, respectively.

    Args:
        catalog: Film table with genres and keywords columns.
        count: Number of queries to sample.
        seed: Random seed for shuffling catalog rows.
        max_df: Maximum document frequency for an indexed tag.
        rare_df: Maximum document frequency for a rare tag.

    Returns:
        Positive candidate grades for each query. Both query and candidate
        keys are zero-based catalog row positions.

    Raises:
        ValueError: The requested count is nonpositive or exceeds the number
            of eligible queries.
    """
    if count < 1:
        raise ValueError("count must be positive")

    genres = catalog["genres"].fillna("").to_numpy()
    keywords = catalog["keywords"].fillna("").to_numpy()
    postings = keyword_index(keywords, max_df)
    rng = np.random.default_rng(seed)
    queries = {}
    for row in rng.permutation(len(catalog)):
        grades = judge(int(row), keywords, genres, postings, rare_df)
        if len(grades) >= 2 and 2 in grades.values():
            queries[int(row)] = grades
            if len(queries) == count:
                return queries

    raise ValueError(f"Only {len(queries)} eligible queries, requested {count}")
