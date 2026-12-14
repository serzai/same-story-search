"""ONNX inference without importing PyTorch into the FAISS process."""

import pathlib
import platform

import numpy as np
import onnxruntime as ort
import tokenizers

from samestory import quantization

ROOT = pathlib.Path("outputs/iteration2")
MODELS = pathlib.Path("outputs/iteration1/models")
RERANKER = ROOT / "reranker"
RU_ADAPTER = ROOT / "ru_adapter.npz"
CHECKPOINT = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


def batch_inputs(items: list[tokenizers.Encoding]) -> dict[str, np.ndarray]:
    """Builds padded int64 model inputs for both XLM-R tokenizers."""
    if not items:
        raise ValueError("Cannot encode an empty batch")
    return {
        "input_ids": np.asarray([item.ids for item in items], dtype=np.int64),
        "attention_mask": np.asarray(
            [item.attention_mask for item in items], dtype=np.int64
        ),
    }


class _Session:
    """CPU session and tokenizer shared by encoders of one kind."""

    def __init__(
        self, model: pathlib.Path, vocab: pathlib.Path, threads: int
    ) -> None:
        self.tokenizer = tokenizers.Tokenizer.from_file(str(vocab))
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )


class QueryEncoder(_Session):
    """E5 query embeddings with the same pooling as iteration 1."""

    def __init__(self, threads: int = 1) -> None:
        """Loads the INT8 query encoder and the matching E5 tokenizer."""
        super().__init__(
            MODELS / "e5_int8.onnx",
            pathlib.Path("data/e5/tokenizer.json"),
            threads,
        )

    def __call__(self, text: str) -> np.ndarray:
        """Encodes one unprefixed query as a normalized 768-vector."""
        inputs = batch_inputs([self.tokenizer.encode("query: " + text)])
        hidden = self.session.run(None, inputs)[0]
        return quantization.mean_pool_numpy(hidden, inputs["attention_mask"])[0]


class RussianAdapter:
    """Aligns Russian query vectors with English plots in PCA space."""

    def __init__(self, path: pathlib.Path) -> None:
        """Loads the fitted projection for the 256-dimensional FAISS index."""
        with np.load(path, allow_pickle=False) as data:
            self.weight = data["weight"].astype(np.float32)
            self.bias = data["bias"].astype(np.float32)
        if self.weight.shape != (256, 256) or self.bias.shape != (256,):
            raise ValueError("Invalid Russian adapter dimensions")
        if (
            not np.isfinite(self.weight).all()
            or not np.isfinite(self.bias).all()
        ):
            raise ValueError("Non-finite Russian adapter weights")

    def __call__(self, vector: np.ndarray) -> np.ndarray:
        """Returns a unit vector for inner-product search."""
        aligned = vector @ self.weight + self.bias
        norm = np.linalg.norm(aligned)
        return aligned / norm if norm else vector


class Reranker(_Session):
    """Multilingual mMARCO cross-encoder for a single query's shortlist."""

    def __init__(self, threads: int = 1) -> None:
        """Loads the quantized model for this CPU architecture."""
        arm = platform.machine().lower() in {"arm64", "aarch64"}
        name = "model_qint8_arm64.onnx" if arm else "model_quint8_avx2.onnx"
        super().__init__(RERANKER / name, RERANKER / "tokenizer.json", threads)

    def __call__(self, text: str, documents: list[str]) -> np.ndarray:
        """Returns one raw logit per pair in the original document order."""
        pairs = self.tokenizer.encode_batch([(text, doc) for doc in documents])
        inputs = batch_inputs(pairs)
        return self.session.run(None, inputs)[0].reshape(-1)
