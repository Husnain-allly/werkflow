"""Ask WerkFlow a question from the terminal.

Usage:
    python scripts/ask.py "Streams jobs don't pick up environment variables after upgrade to 4.1.1.1"
    python scripts/ask.py            # interactive: type questions, empty line to quit
"""

from __future__ import annotations

import sys
from pathlib import Path

from werkflow.data.techqa import load_corpus
from werkflow.llm import OllamaLLM
from werkflow.rag import RagPipeline
from werkflow.retrieval.bm25 import BM25Retriever
from werkflow.retrieval.hybrid import HybridRetriever
from werkflow.retrieval.vector import VectorRetriever

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "techqa"


def show(rag: RagPipeline, question: str) -> None:
    out = rag.answer(question)
    print("\nSources searched:")
    for p in out.passages:
        title = p.text.split("\n", 1)[0][:90]
        print(f"  [{p.number}] {p.doc_id}  {title}")
    print(f"\nCheck: {out.evidence}")
    if out.answerable:
        print(f"\nAnswer:\n{out.answer}")
        print(f"\nCited documents: {', '.join(out.cited_doc_ids) or '(none)'}")
    else:
        print("\nAnswer: I could not find this in the documentation.")
    print(f"\n({out.llm_seconds:.1f}s, {out.prompt_tokens} prompt tokens)\n")


def main() -> None:
    print("Loading search index and models ...")
    docs = load_corpus(RAW)
    vector = VectorRetriever("bge-small-en")
    rag = RagPipeline(HybridRetriever([BM25Retriever(docs), vector]), vector, OllamaLLM())
    if len(sys.argv) > 1:
        show(rag, " ".join(sys.argv[1:]))
        return
    while question := input("Question (empty to quit): ").strip():
        show(rag, question)


if __name__ == "__main__":
    main()
