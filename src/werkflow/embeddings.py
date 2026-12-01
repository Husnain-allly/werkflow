"""Local embedding models (free, run on the Mac GPU via MPS when available)."""

from __future__ import annotations

import re
from pathlib import Path
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    name: str  # Hugging Face id
    dim: int
    query_prefix: str = ""
    doc_prefix: str = ""


MODELS = {
    "bge-small-en": ModelSpec(
        "BAAI/bge-small-en-v1.5",
        384,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    # Fine-tuned on TechQA TRAIN by scripts/finetune_embeddings.py (local path, not on the Hub).
    "bge-small-techqa": ModelSpec(
        str(Path(__file__).resolve().parents[2] / "models" / "bge-small-techqa"),
        384,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
    "e5-small-multi": ModelSpec(
        "intfloat/multilingual-e5-small", 384, query_prefix="query: ", doc_prefix="passage: "
    ),
}


def table_name(model_key: str) -> str:
    return "emb_" + re.sub(r"[^a-z0-9]+", "_", model_key.lower())


class Embedder:
    def __init__(self, model_key: str, max_seq_length: int = 384):
        from sentence_transformers import SentenceTransformer
        import torch

        self.spec = MODELS[model_key]
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(self.spec.name, device=device)
        self.model.max_seq_length = max_seq_length

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)

    def embed_docs(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._encode([self.spec.doc_prefix + t for t in texts], batch_size)

    def embed_queries(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        return self._encode([self.spec.query_prefix + t for t in texts], batch_size)
