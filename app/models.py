"""STEP 3 - The two AI models that run on our own machine. No API key needed.

Embedder: turns one text into 384 numbers that stand for its meaning.
Reranker: reads a question and a text together and scores how well they match.
          Used only by the evaluation, not by the live app.

Why ONNX Runtime and not PyTorch? PyTorch needs far more memory and disk.
Free hosting gives us 512 MB of memory, so we use the light option.
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODELS = Path(__file__).resolve().parent.parent / "models"


class OnnxModel:
    def __init__(self, folder: str, max_tokens: int):
        self.tokenizer = Tokenizer.from_file(str(MODELS / folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False  # slightly slower, much less memory
        self.session = ort.InferenceSession(str(MODELS / folder / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def run(self, texts: list) -> tuple[np.ndarray, np.ndarray]:
        encoded = self.tokenizer.encode_batch(texts)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        output = self.session.run(None, {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        })[0]
        return output, mask


class Embedder(OnnxModel):
    def __init__(self):
        super().__init__("embedder", max_tokens=256)
        self._counter = Tokenizer.from_file(str(MODELS / "embedder" / "tokenizer.json"))
        self._counter.no_truncation()
        self._counter.no_padding()

    def count_tokens(self, text: str) -> int:
        return len(self._counter.encode(text, add_special_tokens=False).ids)

    def embed(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), batch_size):
            words, mask = self.run(texts[i : i + batch_size])
            # The model gives one vector per token. Average them into one per text,
            # ignoring the padding that only exists to make all rows the same length.
            mask = mask[:, :, None]
            vectors.append((words * mask).sum(axis=1) / mask.sum(axis=1))
        result = np.vstack(vectors).astype(np.float32)
        # Make every vector length 1. Then cosine similarity is just a dot product.
        return result / np.linalg.norm(result, axis=1, keepdims=True)


class Reranker(OnnxModel):
    def __init__(self):
        super().__init__("reranker", max_tokens=384)

    def score(self, question: str, texts: list[str]) -> np.ndarray:
        scores = [self.run([(question, t) for t in texts[i : i + 5]])[0][:, 0]
                  for i in range(0, len(texts), 5)]
        return np.concatenate(scores)
