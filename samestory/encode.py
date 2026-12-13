"""Encodes the catalog and queries locally or as a standalone Kaggle script."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import os
import pathlib
import time
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

# PyTorch and FAISS may load incompatible OpenMP runtimes on macOS.
if TYPE_CHECKING:
    import torch

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

MODEL = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Averages unmasked tokens and L2-normalizes each embedding."""
    from torch.nn import functional  # pylint: disable=import-outside-toplevel

    weights = mask.unsqueeze(-1)
    pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
    return functional.normalize(pooled, dim=1)


class Encoder:
    """Encodes prefixed texts with the pinned E5 checkpoint.

    Attributes:
        device: PyTorch device for inference.
        tokenizer: Tokenizer associated with the checkpoint.
        model: E5 model in FP32 evaluation mode.
    """

    def __init__(self, device: str, model: str | pathlib.Path = MODEL):
        """Loads model weights from the hub or a local checkpoint."""
        import transformers  # pylint: disable=import-outside-toplevel

        self.device = device
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            model, revision=REVISION
        )
        self.model = (
            transformers.AutoModel.from_pretrained(model, revision=REVISION)
            .float()
            .eval()
            .to(device)
        )

    def __call__(self, texts: list[str]) -> np.ndarray:
        """Returns one normalized FP32 vector per input text."""
        import torch  # pylint: disable=import-outside-toplevel

        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**batch).last_hidden_state
            return mean_pool(hidden, batch.attention_mask).cpu().numpy()


def encode_batch(
    texts: list[str],
    prefix: str,
    encoder: Callable[[list[str]], np.ndarray],
    batch_size: int,
) -> np.ndarray:
    """Encodes length-sorted batches and restores the original row order."""
    # Group similarly sized texts to reduce padding.
    order = np.argsort([len(s) for s in texts], kind="stable")
    for start in range(0, len(texts), batch_size):
        rows = order[start : start + batch_size]
        batch = encoder([f"{prefix}: {texts[i]}" for i in rows])
        if start == 0:
            vectors = np.empty((len(texts), batch.shape[1]), dtype=np.float32)
        vectors[rows] = batch
        if start % (batch_size * 200) == 0:
            print(f"{prefix} {start + len(rows)}/{len(texts)}", flush=True)
    return vectors


def export(
    source: pathlib.Path,
    output: pathlib.Path,
    encoder: Callable[[list[str]], np.ndarray],
    batch_size: int = 128,
) -> None:
    """Writes document and query matrices with matching TMDB ID arrays."""
    output.mkdir(exist_ok=True, parents=True)
    catalog = pd.read_parquet(
        source / "catalog.parquet", columns=["id", "overview"]
    )
    queries = pd.read_csv(source / "queries.csv", keep_default_na=False)
    for frame, field, prefix, name, key in [
        (queries, "query_id", "query", "queries", "query_ids"),
        (catalog, "id", "passage", "vectors", "ids"),
    ]:
        vectors = encode_batch(
            frame.overview.tolist(), prefix, encoder, batch_size
        )
        np.save(output / f"{name}.npy", vectors)
        np.save(output / f"{key}.npy", frame[field].to_numpy(dtype=np.int64))


def verify_source(source: pathlib.Path) -> str:
    """Checks the two encoder inputs and returns the manifest SHA-256 digest."""
    # Kaggle runs this script without the rest of the package.
    manifest = (source / "manifest.json").read_bytes()
    hashes = json.loads(manifest)["sha256"]
    for name in ("catalog.parquet", "queries.csv"):
        with (source / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != hashes[name]:
                raise ValueError(f"Checksum mismatch: {name}")
    return hashlib.sha256(manifest).hexdigest()


def locations(
    kaggle: pathlib.Path, device: str
) -> tuple[pathlib.Path, pathlib.Path]:
    """Resolves input and output directories, requiring a GPU on Kaggle."""
    if not kaggle.exists():
        return pathlib.Path("data"), pathlib.Path("outputs")
    if device != "cuda":
        raise RuntimeError("Enable a GPU accelerator in Kaggle")
    source = next((kaggle / "input").rglob("catalog.parquet")).parent
    return source, kaggle / "working"


def main() -> None:
    """Encodes both inputs and records runtime and GPU memory usage."""
    import torch  # pylint: disable=import-outside-toplevel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    source, output = locations(pathlib.Path("/kaggle"), device)
    digest = verify_source(source)
    torch.manual_seed(20260605)
    torch.set_float32_matmul_precision("highest")
    model = source / "e5"
    encoder = Encoder(device, model if model.is_dir() else MODEL)
    start = time.perf_counter()
    export(source, output, encoder, batch_size=128 if device == "cuda" else 16)
    stats = {
        "model": MODEL,
        "revision": REVISION,
        "pooling": "masked mean + L2",
        "dtype": "float32",
        "device": device,
        "torch": torch.__version__,
        "seconds": time.perf_counter() - start,
        "gpu_peak_bytes": 0,
        "manifest_sha256": digest,
    }
    if device == "cuda":
        stats["device"] = torch.cuda.get_device_name()
        stats["gpu_peak_bytes"] = torch.cuda.max_memory_allocated()
    (output / "encoding.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(stats, flush=True)


if __name__ == "__main__":
    main()
