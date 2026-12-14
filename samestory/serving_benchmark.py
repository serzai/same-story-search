"""Measures a single warmed search worker with the actual serving code."""

import json
import platform
import resource
import sys
import time

import numpy as np

from samestory import batch
from samestory import dataset
from samestory import service


def measure(engine: service.Engine, mode: service.Mode) -> dict:
    """Times the same movie IDs and original, untranslated prompts per mode."""
    prompts = batch.questions(True)
    rows = prompts[
        prompts.query_id.isin([1, 2, 5, 6, 9, 10, 21, 22, 25, 26, 29, 30])
    ]
    tasks = [
        ("", int(row.source_id)) if row.query_id <= 20 else (row.text, None)
        for row in rows.itertuples()
    ]
    engine.search(*tasks[0], mode, True, None)
    engine.search(*tasks[-1], mode, True, None)
    samples = [
        engine.search(*pair, mode, True, None)["timing"] for pair in tasks
    ]
    times = {
        stage: [result[stage] for result in samples] for stage in samples[0]
    }
    return {
        "query_ids": rows.query_id.tolist(),
        "p50_ms": float(np.median(times["total_ms"])),
        "p95_ms": float(np.percentile(times["total_ms"], 95)),
        "qps": 1000 / float(np.mean(times["total_ms"])),
        "stage_p50": {k: float(np.median(v)) for k, v in times.items()},
        "samples": samples,
    }


def main() -> None:
    """Writes independent timings, including lookup and response assembly."""
    start = time.perf_counter()
    engine = (
        service.Engine.load()
        if dataset.check(dataset.DATA).get("version") == "rated-1"
        else service.Engine.original()
    )
    summary = {
        "device": platform.machine(),
        "python": platform.python_version(),
        "load_seconds": time.perf_counter() - start,
        "encoder_threads": 1,
        "reranker_threads": 3,
        "systems": {},
    }
    for name in ("bm25", "dense", "hybrid", "final"):
        result = measure(engine, name)
        summary["systems"][name] = result
        print(name, round(result["p50_ms"], 1), "ms", flush=True)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    path = dataset.REPORTS / "iteration2/serving.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
