"""Long-lived objects the API needs (indexes, models, DB), built once at startup."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from werkflow.chunking import extract_title

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "techqa"
RESULTS = ROOT / "results"


@dataclass
class Ticket:
    id: str
    subject: str
    body: str


def ticket_from_question(qid: str, text: str) -> Ticket:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    subject = lines[0] if lines else qid
    if len(subject) > 120:
        subject = subject[:117].rstrip() + "..."
    return Ticket(qid, subject, text.strip())


@dataclass
class Services:
    rag: object  # RagPipeline
    llm: object  # OllamaLLM (drafting)
    store: object  # DraftStore
    documents: dict[str, str]  # doc_id -> full text
    tickets: dict[str, Ticket]  # inbox, insertion-ordered

    def document_title(self, doc_id: str) -> str:
        return extract_title(self.documents.get(doc_id, doc_id))


def build_services(embedding_model: str = "bge-small-en") -> Services:
    """Postgres + pgvector by default. WERKFLOW_BACKEND=memory (hosted demo): vectors from
    WERKFLOW_VECTORS_DIR (default data/deploy) and an in-memory draft store, no database."""
    import os

    from werkflow.data.techqa import load_corpus, load_questions
    from werkflow.gate import Gate
    from werkflow.llm import make_llm
    from werkflow.rag import RagPipeline
    from werkflow.retrieval.bm25 import BM25Retriever
    from werkflow.retrieval.hybrid import HybridRetriever

    docs = load_corpus(RAW)
    bm25 = BM25Retriever(docs)
    if os.environ.get("WERKFLOW_BACKEND", "postgres") == "memory":
        from werkflow.retrieval.memory_vector import MemoryVectorRetriever
        from werkflow.store import MemoryDraftStore

        vector = MemoryVectorRetriever(os.environ.get("WERKFLOW_VECTORS_DIR", ROOT / "data" / "deploy"), embedding_model)
        store = MemoryDraftStore()
    else:
        from werkflow.db import connect
        from werkflow.retrieval.vector import VectorRetriever
        from werkflow.store import DraftStore

        vector = VectorRetriever(embedding_model)
        store = DraftStore(connect())
    llm = make_llm()
    rag = RagPipeline(HybridRetriever([bm25, vector]), vector, llm, gate=Gate.load(), gate_retrievers=(bm25, vector))
    # Inbox: real customer questions from the held-out DEV split.
    tickets = {q.id: ticket_from_question(q.id, q.question) for q in load_questions(RAW) if q.split == "DEV"}
    return Services(rag, llm, store, {d.id: d.text for d in docs}, tickets)


def load_eval_summary() -> dict:
    """Headline numbers from saved experiment files, for the evaluation dashboard."""

    def summary(name: str) -> dict | None:
        path = RESULTS / name
        return json.loads(path.read_text())["summary"] if path.exists() else None

    retrieval = []
    for label, file in [
        ("BM25", "bm25_dev.json"),
        ("Vector (bge-small)", "vector-bge-small-en_dev.json"),
        ("Hybrid (RRF)", "hybrid-bge-small-en_dev.json"),
        ("Hybrid + reranker", "hybrid-bge-small-en+rerank-minilm-c30_dev.json"),
        ("Vector (fine-tuned)", "vector-bge-small-techqa_dev.json"),
        ("Hybrid (fine-tuned)", "hybrid-bge-small-techqa_dev.json"),
    ]:
        s = summary(file)
        if s:
            retrieval.append({"retriever": label, **{k: s[k] for k in ("recall@1", "recall@5", "recall@10", "mrr@10", "latency_ms_p95")}})
    gate_path = RESULTS / "gate_dev.json"
    return {
        "retrieval": retrieval,
        "answers": summary("answers_qwen3-4b-instruct_dev_prompt-v3.json"),
        "gate": json.loads(gate_path.read_text()) if gate_path.exists() else None,
    }
