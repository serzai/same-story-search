"""Evaluates the immutable judged rankings and the full automatic run."""

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

from samestory import batch
from samestory import cascade
from samestory import dataset
from samestory import judging
from samestory import metrics
from samestory import run

REPORT = pathlib.Path("reports/iteration2")
LABELS = REPORT / "labels"
MODEL = judging.REPORTS / "ablations/model"
RUSSIAN = REPORT / "russian"
RATED = pathlib.Path("reports/rated/russian")
RECENCY = REPORT / "recency"
SYSTEMS = judging.SYSTEMS + judging.ABLATIONS


def frozen_pool() -> judging.Pool:
    """Restores exactly the top tens presented to the model judges."""
    frame = pd.read_csv(judging.REPORTS / "top10.csv")
    frames = {name: frame[frame.system == name] for name in SYSTEMS}
    return judging.Pool.create(pd.read_csv(judging.QUERIES), frames)


def disjoint(
    queries: pd.DataFrame,
    genres: dict[int, str],
    rankings: dict[int, list[int]],
) -> float:
    """Returns the disjoint genre fraction for queries with a source movie."""
    fractions = []
    for query in queries.dropna(subset=["source_id"]).itertuples():
        movies = rankings[query.query_id][:10]
        overlaps = cascade.overlaps(
            genres[int(query.source_id)], (genres[i] for i in movies)
        )
        fractions.append(np.mean(overlaps == 0))
    return float(np.mean(fractions))


def agreement(primary: pd.DataFrame, repeated: pd.DataFrame) -> dict:
    """Computes exact agreement and linearly weighted Cohen's kappa."""
    keys = ["source", "pool_id", "query_id", "id"]
    expected = primary[primary.query_id.isin(repeated.query_id)]
    pairs = expected.merge(
        repeated, on=keys, validate="one_to_one", suffixes=("", "_other")
    )
    if (
        len(pairs) != len(repeated)
        or len(pairs) != len(expected)
        or not len(pairs)
        or not pairs.grade_other.isin([0, 1, 2]).all()
    ):
        raise ValueError("Invalid repeated judgment set")
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (pairs.grade, pairs.grade_other), 1)
    distance = np.abs(np.subtract.outer(np.arange(3), np.arange(3)))
    chance = np.outer(matrix.sum(1), matrix.sum(0)) / len(pairs)
    baseline = float((chance * distance).sum())
    error = float((matrix * distance).sum())
    return {
        "query_ids": sorted(pairs.query_id.unique().tolist()),
        "n_pairs": len(pairs),
        "agreement": float(np.trace(matrix) / len(pairs)),
        "linear_kappa": 1 - error / baseline if baseline else None,
        "confusion": matrix.tolist(),
    }


def _write(path: pathlib.Path, result: dict) -> None:
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def judged() -> judging.Pool:
    """Evaluates only frozen rankings and keeps repeat labels out of qrels."""
    pool = frozen_pool()
    paths = sorted(LABELS.glob("part*.csv"))
    grades = pool.read_labels(paths, "model")
    judging.evaluate(pool, grades, MODEL, "model")
    primary = pd.concat([pd.read_csv(p) for p in paths])
    repeats = pd.concat(
        [pd.read_csv(p) for p in sorted(LABELS.glob("repeat*.csv"))]
    )
    check = agreement(primary, repeats)
    check["primary_counts"] = primary.grade.value_counts().sort_index().tolist()
    _write(MODEL / "agreement.json", check)
    return pool


def russian(rated: bool = False) -> dict:
    """Compares versions within a single pool of Russian judgments."""
    folder = RATED if rated else RUSSIAN
    queries = pd.read_csv(judging.QUERIES)
    queries = queries[queries.language == "ru"]
    ranks = pd.read_csv(folder / "top10.csv")
    methods = (
        ("v2", "rated", "refit", "mix")
        if rated
        else ("original", "no_bm25", "v1", "v2")
    )
    frames = {name: group for name, group in ranks.groupby("system")}
    pool = judging.Pool.create(queries, frames, required=methods)
    labels = pool.read_labels([folder / "labels.csv"], "model")
    scores = {
        name: metrics.evaluate_queries(
            pool.rankings[name], labels, queries.query_id
        )
        for name in methods
    }
    result = {
        "pool_id": pool.key,
        "n_queries": len(queries),
        "n_pairs": len(pool.items),
        "systems": {
            name: metrics.summarize_metrics(rows)
            for name, rows in scores.items()
        },
    }
    if rated:
        for variant in ("refit", "mix"):
            result[f"{variant}_vs_rated"] = metrics.wilcoxon_test(
                scores[variant]["ndcg@10"], scores["rated"]["ndcg@10"]
            )
        return result
    repeat = pd.read_csv(RUSSIAN / "repeat.csv")
    if (
        repeat.duplicated(["query_id", "id"]).any()
        or not repeat.grade.isin([0, 1, 2]).all()
        or any(
            r.id not in labels.get(r.query_id, {}) for r in repeat.itertuples()
        )
    ):
        raise ValueError("Invalid repeated Russian judgments")
    matches = sum(
        labels[r.query_id][r.id] == r.grade for r in repeat.itertuples()
    )
    return {
        **result,
        "repeat_matches": int(matches),
        "repeat_count": len(repeat),
        "v2_vs_v1": metrics.wilcoxon_test(
            scores["v2"]["ndcg@10"], scores["v1"]["ndcg@10"]
        ),
    }


def recency() -> dict:
    """Replays the optional year bonus on the server's frozen shortlists."""
    queries = pd.read_csv(judging.QUERIES)
    candidates = pd.read_csv(RECENCY / "shortlist.csv")
    if not candidates.groupby("query_id").size().eq(cascade.PAIRS).all():
        raise ValueError("Incomplete recency shortlist")
    frames = {}
    for name in ("v2", "recent"):
        frame = candidates.copy()
        if name == "recent":
            frame.score += cascade.year_bonus(frame.year.to_numpy())
        frame = frame.sort_values(
            ["query_id", "score", "id"], ascending=[True, False, True]
        )
        frame["rank"] = frame.groupby("query_id").cumcount() + 1
        frames[name] = frame
    pool = judging.Pool.create(queries, frames, required=("v2", "recent"))
    labels = pool.read_labels([RECENCY / "labels.csv"], "model")
    summary = {}
    scores = {}
    for name, ranks in pool.rankings.items():
        top = frames[name].query("rank <= 10")
        scores[name] = metrics.evaluate_queries(ranks, labels, queries.query_id)
        summary[name] = {
            "ndcg@10": float(scores[name]["ndcg@10"].mean()),
            "mrr@10": float(scores[name]["mrr@10"].mean()),
            "mean_year@3": float(top.loc[top["rank"] <= 3, "year"].mean()),
            "mean_year@10": float(top.year.mean()),
            "since_2020": int(top.year.ge(2020).sum()),
            "before_2000": int(top.year.lt(2000).sum()),
        }
    return {
        "pool_id": pool.key,
        "n_queries": len(queries),
        "n_pairs": len(pool.items),
        "systems": summary,
        "recent_vs_v2": metrics.wilcoxon_test(
            scores["recent"]["ndcg@10"], scores["v2"]["ndcg@10"]
        ),
    }


def compare_live(pool: judging.Pool) -> None:
    """Detects drift in new rankings without grading unseen pairs as zero."""
    folder = batch.BLIND / "rankings"
    frames = {s: pd.read_parquet(folder / f"{s}.parquet") for s in SYSTEMS}
    live = judging.Pool.create(pool.queries, frames)
    diff = {
        name: sum(
            ranked != live.rankings[name][q]
            for q, ranked in pool.rankings[name].items()
        )
        for name in SYSTEMS
    }
    result = {
        "frozen_pool": pool.key,
        "current_pool": live.key,
        "changed_top_tens": diff,
    }
    _write(batch.BLIND / "replay.json", result)
    print(json.dumps(result, indent=2))
    if any(diff.values()):
        print("Rankings changed. Only the frozen run is scored here.")


def automatic(queries: pd.DataFrame, genres: dict[int, str]) -> pd.DataFrame:
    """Measures the fixed systems and the genre penalty sweep on all queries."""
    qids = queries.query_id.tolist()
    labels = metrics.load_qrels(dataset.DATA / "qrels.csv")
    tables = {}
    summary = {}
    sweep = {
        0.0: "no_penalty",
        0.25: "lambda_0.25",
        0.5: "lambda_0.5",
        1.0: "final",
        2.0: "lambda_2",
    }
    folder = batch.AUTO / "rankings"
    for name in dict.fromkeys([*SYSTEMS, *sweep.values()]):
        path = (run.OUTPUT if name == "numpy" else folder) / f"{name}.parquet"
        frame = pd.read_parquet(path, filters=[("rank", "<=", 10)])
        ranks = metrics.rankings_from_frame(frame)
        if set(ranks) != set(qids) or any(
            len(hits) != 10 or len(set(hits)) != 10 or q in hits
            for q, hits in ranks.items()
        ):
            raise ValueError(f"Invalid top-10 rankings for {name}")
        table = metrics.evaluate_queries(ranks, labels, qids, k=10)
        tables[name] = table
        summary[name] = metrics.summarize_metrics(table)
        summary[name]["disjoint@10"] = disjoint(queries, genres, ranks)

    scores = pd.concat(tables, names=["system"]).reset_index(level=0)
    scores.to_csv(batch.AUTO / "per_query.csv", index=False)
    ndcg = scores.pivot(index="query_id", columns="system", values="ndcg@10")
    _write(REPORT / "comparisons.json", judging.comparisons(ndcg))
    pd.DataFrame.from_dict(
        {weight: summary[name] for weight, name in sweep.items()},
        orient="index",
    ).to_csv(REPORT / "lambda.csv", index_label="lambda")
    return pd.DataFrame.from_dict(summary, orient="index").loc[list(SYSTEMS)]


def study(pool: judging.Pool) -> None:
    """Writes one comparison table with both sets and the source-only slice."""
    movies = pd.read_parquet(
        dataset.DATA / "catalog.parquet", columns=["id", "genres"]
    )
    genres = movies.set_index("id").genres.to_dict()
    auto = automatic(batch.questions(False), genres)
    scores = pd.read_csv(MODEL / "per_query.csv")
    with_source = pool.queries.dropna(subset=["source_id"]).query_id
    tables = {"auto": auto}
    for subset, mask in {
        "model": scores.query_id.notna(),
        "model_source": scores.query_id.isin(with_source),
        "model_text": ~scores.query_id.isin(with_source),
    }.items():
        values = scores[mask].drop(columns="query_id")
        table = values.groupby("system", sort=False).mean()
        if subset != "model_text":
            table["disjoint@10"] = [
                disjoint(pool.queries, genres, pool.rankings[s])
                for s in table.index
            ]
        tables[subset] = table
    pd.concat(tables, names=["sample", "system"]).to_csv(
        REPORT / "comparison.csv"
    )


def main() -> None:
    """Replays frozen judgments alone, or also scores the full live run."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frozen", action="store_true")
    mode.add_argument("--auto-only", action="store_true")
    args = parser.parse_args()
    if args.auto_only:
        films = pd.read_parquet(
            dataset.DATA / "catalog.parquet", columns=["id", "genres"]
        )
        genres = films.set_index("id").genres.to_dict()
        auto = automatic(batch.questions(False), genres)
        auto.to_csv(REPORT / "automatic.csv", index_label="system")
        return
    pool = judged()
    _write(RUSSIAN / "metrics.json", russian())
    _write(RATED / "metrics.json", russian(rated=True))
    _write(RECENCY / "metrics.json", recency())
    if not args.frozen:
        compare_live(pool)
        study(pool)


if __name__ == "__main__":
    main()
