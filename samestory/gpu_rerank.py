"""Scores the fixed automatic evaluation shortlist on a Kaggle GPU."""

import argparse
import base64
import hashlib
import io
import json
import os
import pathlib
import time

import numpy as np
import pandas as pd

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
PAYLOAD = ""
MANIFEST = ""


def prepare(folder: pathlib.Path) -> None:
    """Bundles row numbers into a private kernel, without queries or labels."""
    manifest = pathlib.Path("data/manifest.json").read_bytes()
    if json.loads(manifest).get("version") != "rated-1":
        raise ValueError("Expected rated-1")
    path = pathlib.Path("outputs/iteration2/auto/shortlist.npz")
    cache = io.BytesIO()
    with np.load(path) as arrays:
        np.savez_compressed(
            cache, rows=arrays["rows"], query_ids=arrays["query_ids"]
        )
    payload = base64.b64encode(cache.getvalue()).decode()
    code = pathlib.Path(__file__).read_text()
    code = code.replace('PAYLOAD = ""', f'PAYLOAD = "{payload}"', 1)
    digest = hashlib.sha256(manifest).hexdigest()
    code = code.replace('MANIFEST = ""', f'MANIFEST = "{digest}"', 1)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "score.py").write_text(code)
    metadata = {
        "id": "serzai/same-story-rated-reranker",
        "title": "Same Story Rated Reranker",
        "code_file": "score.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["serzai/same-story-rated-movies"],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))


def score() -> None:
    """Scores length-sorted pairs in FP32, restoring the candidate order."""
    os.environ["USE_TF"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    import torch  # pylint: disable=import-outside-toplevel
    import transformers  # pylint: disable=import-outside-toplevel

    torch.manual_seed(20260605)
    print(torch.cuda.get_device_name(), flush=True)
    root = next(pathlib.Path("/kaggle/input").rglob("catalog.parquet")).parent
    digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    if digest != MANIFEST:
        raise ValueError("Different dataset version")
    queries = pd.read_csv(root / "queries.csv", keep_default_na=False)
    catalog = pd.read_parquet(root / "catalog.parquet", columns=["overview"])
    with np.load(io.BytesIO(base64.b64decode(PAYLOAD))) as saved:
        rows, qids = saved["rows"], saved["query_ids"]
    if not np.array_equal(queries.query_id, qids) or rows.min() < 0:
        raise ValueError("Misaligned shortlist")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION
    )
    model = (
        transformers.AutoModelForSequenceClassification.from_pretrained(
            MODEL, revision=REVISION
        )
        .float()
        .eval()
        .cuda()
    )
    docs = catalog.overview.to_numpy()[rows.ravel()]
    texts = np.repeat(queries.overview.to_numpy(), rows.shape[1])
    lengths = [len(q) + len(d) for q, d in zip(texts, docs, strict=True)]
    order = np.argsort(lengths, kind="stable")
    scores = np.empty(len(order), dtype=np.float32)
    start = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(order), 96):
            part = order[i : i + 96]
            inputs = tokenizer(
                texts[part].tolist(),
                docs[part].tolist(),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to("cuda")
            scores[part] = model(**inputs).logits.flatten().cpu().numpy()
            if i % 4800 == 0:
                print("Pairs", i + len(part), flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite reranker scores")
    elapsed = time.perf_counter() - start
    np.savez(
        "logits.npz",
        rows=rows,
        scores=scores.reshape(rows.shape),
        query_ids=qids,
        elapsed=elapsed,
        gpu=torch.cuda.get_device_name(),
    )
    print("Elapsed seconds", elapsed, flush=True)


if __name__ == "__main__":
    if PAYLOAD:
        score()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("folder", type=pathlib.Path)
        prepare(parser.parse_args().folder)
