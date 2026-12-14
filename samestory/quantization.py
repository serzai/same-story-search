"""CPU query-encoder export, INT8 quantization, and inference helpers (Exp. 3).

Keeps the exact checkpoint, revision, tokenization, query prefix, max_length,
masked mean pooling, and L2 normalization from samestory.encode.
"""

from collections.abc import Sequence
import pathlib
import time

import numpy as np

from samestory import encode

MAX_LENGTH = 512


def mean_pool_numpy(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Applies masked mean pooling and L2 normalization in float32."""
    weights = mask[:, :, None].astype(np.float32)
    denom = np.maximum(weights.sum(axis=1), 1.0)
    pooled = (hidden.astype(np.float32) * weights).sum(axis=1) / denom
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    return pooled / np.maximum(norms, 1e-12)


def onnx_artifact_bytes(model_path: pathlib.Path) -> int:
    """Returns total size in bytes of an ONNX file and any external data."""
    total = model_path.stat().st_size
    data_path = model_path.with_name(f"{model_path.name}.data")
    if data_path.exists():
        total += data_path.stat().st_size
    return total


def export_onnx_fp32(
    output_path: pathlib.Path,
    model_source: str | pathlib.Path = encode.MODEL,
    *,
    opset: int = 17,
) -> pathlib.Path:
    """Exports the pinned E5 encoder backbone to an FP32 ONNX graph.

    Args:
        output_path: Destination .onnx path.
        model_source: HuggingFace model ID or local directory.
        opset: ONNX opset version.

    Returns:
        Path to the exported ONNX model.
    """
    import torch  # pylint: disable=import-outside-toplevel
    import transformers  # pylint: disable=import-outside-toplevel

    output_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = (
        {}
        if pathlib.Path(model_source).is_dir()
        else {"revision": encode.REVISION}
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_source, **kwargs
    )
    model = (
        transformers.AutoModel.from_pretrained(model_source, **kwargs)
        .float()
        .eval()
        .to("cpu")
    )

    class _Backbone(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> torch.Tensor:
            return self.inner(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state

    sample = tokenizer(
        ["query: heist plot in a university"],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    wrapper = _Backbone(model).eval()
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(output_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    return output_path


def quantize_onnx_int8(
    fp32_path: pathlib.Path, int8_path: pathlib.Path
) -> pathlib.Path:
    """Applies dynamic INT8 weight quantization to linear/MatMul operators.

    Quantizes MatMul weights to unsigned 8-bit integers (QUInt8), which
    maps cleanly to CPU MLAS/NEON kernels without needing calibration data.
    """
    from onnxruntime.quantization import (  # pylint: disable=import-outside-toplevel
        QuantType,
    )
    from onnxruntime.quantization import (  # pylint: disable=import-outside-toplevel
        quantize_dynamic,
    )

    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QUInt8,
        use_external_data_format=False,
    )
    return int8_path


class OnnxEncoder:
    """Runs CPU query encoding through an exported ONNX Runtime session.

    Attributes:
        tokenizer: Tokenizer matching the pinned E5 checkpoint.
        session: Configured ONNX Runtime InferenceSession.
    """

    def __init__(
        self,
        model_path: pathlib.Path,
        tokenizer_source: str | pathlib.Path = encode.MODEL,
        *,
        num_threads: int = 1,
    ) -> None:
        """Initializes tokenizer and single/multi-threaded CPU ORT session."""
        import onnxruntime as ort  # pylint: disable=import-outside-toplevel
        import transformers  # pylint: disable=import-outside-toplevel

        kwargs = (
            {}
            if pathlib.Path(tokenizer_source).is_dir()
            else {"revision": encode.REVISION}
        )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            tokenizer_source, **kwargs
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """Encodes prefixed strings into L2-normalized FP32 embeddings."""
        batch = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="np",
        )
        inputs = {
            "input_ids": batch["input_ids"].astype(np.int64),
            "attention_mask": batch["attention_mask"].astype(np.int64),
        }
        hidden = self.session.run(["last_hidden_state"], inputs)[0]
        return mean_pool_numpy(hidden, inputs["attention_mask"])


def benchmark_single_queries(
    encoder_fn,
    texts: Sequence[str],
    *,
    prefix: str = "query",
    warmup: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Warms up and encodes each query individually (batch_size=1) with timing.

    Args:
        encoder_fn: Callable mapping a list of prefixed texts to embeddings.
        texts: Raw query overview strings (without prefix).
        prefix: Prefix prepended to every query string.
        warmup: Number of leading queries run before timing begins.

    Returns:
        Pair of (embeddings matrix (n, dim), per-query latency array in sec).
    """
    prefixed = [f"{prefix}: {text}" for text in texts]
    for text in prefixed[: min(warmup, len(prefixed))]:
        encoder_fn([text])

    vectors = []
    times = np.empty(len(prefixed), dtype=np.float64)
    for i, text in enumerate(prefixed):
        start = time.perf_counter()
        vec = encoder_fn([text])[0]
        times[i] = time.perf_counter() - start
        vectors.append(vec)
    return np.asarray(vectors, dtype=np.float32), times
