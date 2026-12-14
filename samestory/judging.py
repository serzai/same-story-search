"""Builds a blind top-10 pool and scores complete, provenance-tagged labels."""

import argparse
from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

from samestory import judging_ui
from samestory import metrics

ROOT = pathlib.Path("outputs/iteration2/judging")
REPORTS = pathlib.Path("reports/iteration2/judging")
QUERIES = pathlib.Path("queries/iteration2.csv")
SYSTEMS = ("bm25", "numpy", "compressed", "ann", "rrf", "final")
ABLATIONS = ("no_penalty", "no_rerank")
KEYS = ["query_id", "id"]
DEPTH = 10


def _integers(frame: pd.DataFrame, fields: list[str]) -> None:
    """Rejects blanks, booleans and non-integral IDs before any casting."""
    for field in fields:
        if (
            field not in frame
            or frame[field].isna().any()
            or not pd.api.types.is_integer_dtype(frame[field])
        ):
            raise ValueError(f"Expected integers in {field}")


def _ranked_ids(
    frame: pd.DataFrame, sources: Mapping[int, int | None]
) -> dict[int, list[int]]:
    """Validates rank sequences before retaining each complete top ten."""
    _integers(frame, [*KEYS, "rank"])
    if frame.duplicated(KEYS).any() or set(frame.query_id) != sources.keys():
        raise ValueError("Duplicate candidates or inconsistent query IDs")
    if frame.id.le(0).any() or frame.groupby("query_id").size().lt(DEPTH).any():
        raise ValueError("Expected at least ten positive movie IDs per query")
    ordered = frame.sort_values(["query_id", "rank"])
    expected = ordered.groupby("query_id").cumcount() + 1
    if not ordered["rank"].eq(expected).all():
        raise ValueError("Ranks must be consecutive and start at one")
    if frame.id.eq(frame.query_id.map(sources)).any():
        raise ValueError("Source movie occurs in its own ranking")
    return metrics.rankings_from_frame(ordered[ordered["rank"] <= DEPTH])


def _sources(queries: pd.DataFrame) -> dict[int, int | None]:
    """Checks the query manifest and converts absent source IDs to None."""
    _integers(queries, ["query_id"])
    if queries.empty or queries.query_id.duplicated().any():
        raise ValueError("Expected distinct queries")
    if queries.text.fillna("").str.strip().eq("").any():
        raise ValueError("Blank query")
    ids = queries.source_id.dropna()
    if not ids.eq(ids.astype(int)).all() or ids.le(0).any():
        raise ValueError("Expected positive TMDB IDs")
    return {
        row.query_id: None if pd.isna(row.source_id) else int(row.source_id)
        for row in queries.itertuples()
    }


@dataclasses.dataclass
class Pool:
    """Union of distinct candidate movies for each evaluation query.

    Attributes:
        queries: Query manifest including source IDs and original language.
        rankings: Per-system top tens, never serialized into the judging UI.
        items: Randomized candidates with an initially empty grade column.
        key: Fingerprint of the query manifest and deduplicated pair set.
    """

    queries: pd.DataFrame
    rankings: dict[str, dict[int, list[int]]]
    items: pd.DataFrame
    key: str

    @classmethod
    def create(
        cls,
        queries: pd.DataFrame,
        frames: Mapping[str, pd.DataFrame],
        *,
        required: Sequence[str] = ("bm25", "numpy", "final"),
    ) -> "Pool":
        """Builds a seeded blind sample independently of method order."""
        sources = _sources(queries)
        if not set(required).issubset(frames):
            raise ValueError(
                f"Missing rankings: {sorted(set(required) - frames.keys())}"
            )
        rankings = {
            name: _ranked_ids(frame, sources) for name, frame in frames.items()
        }
        pairs = sorted(
            {
                (qid, movie)
                for results in rankings.values()
                for qid, movies in results.items()
                for movie in movies
            }
        )
        manifest = queries.astype({"source_id": "Int64"})
        signature = manifest.sort_values("query_id").to_csv(
            index=False, lineterminator="\n"
        )
        digest = hashlib.sha256((signature + json.dumps(pairs)).encode())
        key = "pool_" + digest.hexdigest()[:20]
        items = pd.DataFrame(pairs, columns=KEYS)
        items.insert(0, "pool_id", key)
        items["grade"] = pd.NA
        rng = np.random.default_rng(metrics.SEED)
        items = items.iloc[rng.permutation(len(items))]
        return cls(queries, rankings, items.reset_index(drop=True), key)

    def read_labels(
        self, paths: Sequence[pathlib.Path], source: str
    ) -> dict[int, dict[int, int]]:
        """Reads one complete export or several disjoint completed shards.

        Args:
            paths: CSV files with pool_id, query_id, id and grade.
            source: Either expert or model.

        Returns:
            All judgments keyed by query ID and TMDB ID, including zeroes.

        Raises:
            ValueError: A label is missing, duplicated, stale or out of range.
        """
        if source not in ("expert", "model") or not paths:
            raise ValueError("Provide the label source and CSV files")
        parts = []
        for path in paths:
            frame = pd.read_csv(path)
            _integers(frame, [*KEYS, "grade"])
            if "source" in frame and not frame.source.eq(source).all():
                raise ValueError("Label source mismatch")
            if "pool_id" not in frame or not frame.pool_id.eq(self.key).all():
                raise ValueError("CSV belongs to a different pool")
            parts.append(frame[[*KEYS, "grade"]])
        labels = pd.concat(parts, ignore_index=True)
        if not labels.grade.isin([0, 1, 2]).all():
            raise ValueError("Every pair needs a grade of 0, 1 or 2")
        if labels.duplicated(KEYS).any():
            raise ValueError("Duplicate judgments across CSV files")
        expected = pd.MultiIndex.from_frame(self.items[KEYS])
        actual = pd.MultiIndex.from_frame(labels[KEYS])
        if len(expected) != len(actual) or not expected.isin(actual).all():
            raise ValueError("Expected exactly the pooled query-movie pairs")
        return {
            int(qid): dict(zip(group.id, group.grade, strict=True))
            for qid, group in labels.groupby("query_id")
        }


def split_queries(queries: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Balances two disjoint assignments by language and by source type."""
    rng = np.random.default_rng(metrics.SEED)
    parts = ([], [])
    for _, group in queries.groupby(
        ["language", queries.source_id.notna()], sort=True
    ):
        for qid in rng.permutation(group.query_id):
            part = min(parts, key=len)
            part.append(int(qid))
    return parts


def _load_movies(
    catalog: pathlib.Path, pool: Pool
) -> dict[int, dict[str, object]]:
    """Loads only the requested rows and fields for display."""
    ids = set(pool.items.id) | set(pool.queries.source_id.dropna().astype(int))
    movies = pd.read_parquet(
        catalog,
        columns=["id", "title", "year", "overview", "genres"],
        filters=[("id", "in", sorted(ids))],
    ).set_index("id")
    if set(movies.index) != ids or not movies.index.is_unique:
        raise ValueError("Catalog does not match the candidate IDs")
    return movies.to_dict(orient="index")


def prepare(pool: Pool, catalog: pathlib.Path, output: pathlib.Path) -> None:
    """Writes one blind form, two disjoint forms and a blank CSV manifest."""
    output.mkdir(parents=True, exist_ok=True)
    movies = _load_movies(catalog, pool)
    pool.items.to_csv(output / "pool.csv", index=False)
    tasks = []
    for row in pool.queries.itertuples():
        ids = pool.items.loc[pool.items.query_id == row.query_id, "id"]
        task = {
            "query_id": row.query_id,
            "text": row.text,
            "items": [{"pool_id": pool.key, "id": i, **movies[i]} for i in ids],
        }
        if pd.notna(row.source_id):
            task["source_title"] = movies[int(row.source_id)]["title"]
        tasks.append(task)
    with (output / "blind.jsonl").open("w", encoding="utf-8") as file:
        for task in tasks:
            print(json.dumps(task, ensure_ascii=False), file=file)
    first, second = split_queries(pool.queries)
    groups = {
        "judge": pool.queries.query_id.to_list(),
        "judge_a": first,
        "judge_b": second,
    }
    for name, qids in groups.items():
        subset = [task for task in tasks if task["query_id"] in qids]
        if subset:
            html = judging_ui.render(pool.key, name, subset)
            (output / f"{name}.html").write_text(html, encoding="utf-8")


def comparisons(scores: pd.DataFrame) -> dict[str, dict]:
    """Applies Holm correction to the two prespecified nDCG comparisons."""
    tests = {
        name: metrics.wilcoxon_test(scores["final"], scores[name])
        for name in ("bm25", "numpy")
    }
    adjusted = metrics.holm_bonferroni([t["p_value"] for t in tests.values()])
    for test, corrected in zip(tests.values(), adjusted, strict=True):
        test["p_holm"] = corrected
    return tests


def evaluate(
    pool: Pool,
    qrels: dict[int, dict[int, int]],
    output: pathlib.Path,
    source: str,
) -> dict:
    """Writes per-query scores, paired tests and up to five failure cases.

    Only queries with a known positive in the pool and imperfect final
    nDCG qualify as failure candidates. The evaluator still includes every
    query in macro averages. It does not infer a cause for any failure.
    """
    output.mkdir(parents=True, exist_ok=True)
    query_ids = pool.queries.query_id.to_list()
    tables = {
        name: metrics.evaluate_queries(ranks, qrels, query_ids, k=DEPTH)
        for name, ranks in pool.rankings.items()
    }
    per_query = pd.concat(tables, names=["system"]).reset_index(level=0)
    per_query.to_csv(output / "per_query.csv", index=False)
    ndcg = per_query.pivot(index="query_id", columns="system", values="ndcg@10")
    results = {
        "source": source,
        "pool_id": pool.key,
        "n_queries": len(query_ids),
        "n_pairs": len(pool.items),
        "queries_without_positives": [
            q for q in query_ids if not any(qrels[q].values())
        ],
        "systems": {
            name: metrics.summarize_metrics(table)
            for name, table in tables.items()
        },
        "comparisons": comparisons(ndcg),
    }
    failures = []
    for qid, score in ndcg["final"].items():
        if score >= 1 or not any(qrels[qid].values()):
            continue
        baseline = ndcg.loc[qid].drop("final")
        ranked = pool.rankings["final"][qid]
        failures.append(
            {
                "query_id": qid,
                "final_ndcg": score,
                "best_other": baseline.idxmax(),
                "gap": baseline.max() - score,
                "final_ids": " ".join(map(str, ranked)),
                "final_grades": " ".join(str(qrels[qid][i]) for i in ranked),
            }
        )
    columns = [
        "query_id",
        "final_ndcg",
        "best_other",
        "gap",
        "final_ids",
        "final_grades",
    ]
    failed = pd.DataFrame(failures, columns=columns).sort_values(
        ["final_ndcg", "gap", "query_id"], ascending=[True, False, True]
    )
    failed.head(5).to_csv(output / "failures.csv", index=False)
    (output / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return results


def main() -> None:
    """Runs the prepare or evaluate stage of the independent judged set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument(
        "--rankings", type=pathlib.Path, default=ROOT / "rankings"
    )
    parser.add_argument("--queries", type=pathlib.Path, default=QUERIES)
    parser.add_argument(
        "--catalog",
        type=pathlib.Path,
        default=pathlib.Path("data/catalog.parquet"),
    )
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--source", choices=("expert", "model"))
    parser.add_argument("--labels", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    systems = SYSTEMS + ABLATIONS if args.ablations else SYSTEMS
    frames = {
        name: pd.read_parquet(args.rankings / f"{name}.parquet")
        for name in systems
    }
    pool = Pool.create(pd.read_csv(args.queries), frames)
    folder = ROOT / "ablations" if args.ablations else ROOT
    if args.stage == "prepare":
        prepare(pool, args.catalog, folder)
        print(f"Prepared {len(pool.items)} pairs in {folder}")
        return
    if not args.labels or not args.source:
        parser.error("evaluate requires --source and --labels")
    labels = pool.read_labels(args.labels, args.source)
    output = REPORTS / "ablations" if args.ablations else REPORTS
    result = evaluate(pool, labels, output / args.source, args.source)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
