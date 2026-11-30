"""BM25 keyword retriever: the baseline every later method must beat."""

from __future__ import annotations

import re

import bm25s

from werkflow.data.techqa import Document

# Keeps version numbers and codes together ("4.1.1.1", "e42", "was-8.5")
# instead of splitting them into meaningless single digits.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")

STOPWORDS = frozenset(
    "a an and are as at be but by for from has have i if in into is it its me my no not of on or "
    "our so such that the their then there these they this to was we were what when where which "
    "while who will with you your can do does how why".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75):
        self.doc_ids = [d.id for d in docs]
        self.index = bm25s.BM25(k1=k1, b=b)
        self.index.index([tokenize(d.text) for d in docs], show_progress=False)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        results, scores = self.index.retrieve([tokens], k=k, show_progress=False)
        return [(self.doc_ids[i], float(s)) for i, s in zip(results[0], scores[0])]
