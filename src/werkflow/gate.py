"""Retrieval-confidence gate: abstain *before* calling the LLM when retrieval looks weak.

A small logistic regression on retrieval signals predicts whether the gold document is
in the LLM's context. It is trained on TRAIN only; the parameters are stored as JSON so
inference needs only numpy. Signals:

- vec_top      cosine similarity of the best chunk (how close the best match is)
- vec_margin   gap between the best and second-best document (is there a clear winner?)
- bm25_top     top BM25 score per query token (keyword evidence, length-normalised)
- bm25_margin  relative gap between BM25 #1 and #2
- agree_top1   BM25 and vector search pick the same #1 document
- overlap_top3 how many of the top 3 documents both methods share
- log_qlen     question length (long forum posts are harder to match)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from werkflow.retrieval.bm25 import tokenize

FEATURES = ["vec_top", "vec_margin", "bm25_top", "bm25_margin", "agree_top1", "overlap_top3", "log_qlen"]
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "gate.json"


def retrieval_features(question: str, bm25, vector, depth: int = 10) -> dict[str, float]:
    b = bm25.search(question, k=depth)
    v = vector.search(question, k=depth)
    n_tokens = max(len(tokenize(question)), 1)
    b1 = b[0][1] if b else 0.0
    b2 = b[1][1] if len(b) > 1 else 0.0
    v1 = v[0][1] if v else 0.0
    v2 = v[1][1] if len(v) > 1 else 0.0
    b_top3 = {d for d, _ in b[:3]}
    v_top3 = {d for d, _ in v[:3]}
    return {
        "vec_top": v1,
        "vec_margin": v1 - v2,
        "bm25_top": b1 / n_tokens,
        "bm25_margin": (b1 - b2) / b1 if b1 > 0 else 0.0,
        "agree_top1": float(bool(b and v and b[0][0] == v[0][0])),
        "overlap_top3": float(len(b_top3 & v_top3)),
        "log_qlen": math.log(n_tokens),
    }


@dataclass
class Gate:
    mean: list[float]
    std: list[float]
    coef: list[float]
    intercept: float
    threshold: float

    def probability(self, feats: dict[str, float]) -> float:
        x = (np.array([feats[f] for f in FEATURES]) - np.array(self.mean)) / np.array(self.std)
        z = float(x @ np.array(self.coef) + self.intercept)
        return 1.0 / (1.0 + math.exp(-z))

    def passes(self, feats: dict[str, float]) -> bool:
        return self.probability(feats) >= self.threshold

    def save(self, path: Path = DEFAULT_PATH, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"features": FEATURES, **self.__dict__, **extra}, indent=2))

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Gate":
        d = json.loads(path.read_text())
        if d["features"] != FEATURES:
            raise ValueError("gate was trained on different features; retrain it")
        return cls(d["mean"], d["std"], d["coef"], d["intercept"], d["threshold"])
