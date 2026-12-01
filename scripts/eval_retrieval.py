"""Evaluate a retriever on TechQA answerable questions.

Usage:
    python scripts/eval_retrieval.py --retriever bm25 --split DEV

Writes results/<retriever>_<split>.json (summary + per-question ranks) so
every experiment is reproducible and comparable.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from werkflow.data.techqa import load_corpus, load_questions
from werkflow.eval.metrics import mean, recall_at_k, reciprocal_rank
from werkflow.retrieval.bm25 import BM25Retriever

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "techqa"
KS = (1, 5, 10, 20)


def build_retriever(name: str, docs, model: str, reranker: str = "minilm", candidates: int = 30):
    if name == "bm25":
        return BM25Retriever(docs)
    if name == "vector":
        from werkflow.retrieval.vector import VectorRetriever

        return VectorRetriever(model)
    if name == "hybrid":
        from werkflow.retrieval.hybrid import HybridRetriever
        from werkflow.retrieval.vector import VectorRetriever

        return HybridRetriever([BM25Retriever(docs), VectorRetriever(model)])
    if name == "rerank":
        from werkflow.retrieval.hybrid import HybridRetriever
        from werkflow.retrieval.rerank import Reranker
        from werkflow.retrieval.vector import VectorRetriever

        vector = VectorRetriever(model)
        hybrid = HybridRetriever([BM25Retriever(docs), vector])
        return Reranker(hybrid, vector, model_key=reranker, candidates=candidates)
    raise ValueError(f"unknown retriever: {name}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--retriever", default="bm25", choices=["bm25", "vector", "hybrid", "rerank"])
    p.add_argument("--model", default="bge-small-en", help="embedding model (vector/hybrid)")
    p.add_argument("--reranker", default="minilm", help="cross-encoder (rerank only)")
    p.add_argument("--candidates", type=int, default=30, help="docs passed to the reranker")
    p.add_argument("--limit", type=int, default=0, help="only the first N questions (quick experiments)")
    p.add_argument("--split", choices=["TRAIN", "DEV", "ALL", "TRAIN-VAL"], default="DEV",
                   help="TRAIN-VAL = the 20%% of TRAIN held out from embedding fine-tuning")
    args = p.parse_args()
    name = args.retriever if args.retriever == "bm25" else f"{args.retriever}-{args.model}"
    if args.retriever == "rerank":
        name = f"hybrid-{args.model}+rerank-{args.reranker}-c{args.candidates}"

    val_ids: set[str] = set()
    if args.split == "TRAIN-VAL":
        val_ids = set(json.loads((ROOT / "data" / "eval" / "train_split.json").read_text())["val"])
    docs = load_corpus(RAW)
    corpus_ids = {d.id for d in docs}
    questions = [
        q
        for q in load_questions(RAW)
        if not q.is_impossible and (args.split == "ALL" or q.split == args.split or q.id in val_ids)
    ]
    if args.limit:
        questions = questions[: args.limit]
        name_suffix = f"_first{args.limit}"
    else:
        name_suffix = ""
    missing = [q.id for q in questions if not set(q.gold_doc_ids) & corpus_ids]
    print(f"corpus={len(docs)} docs | questions={len(questions)} answerable ({args.split})")
    if missing:
        print(f"warning: {len(missing)} questions have no gold doc in the corpus")

    t0 = time.perf_counter()
    retriever = build_retriever(args.retriever, docs, args.model, args.reranker, args.candidates)
    index_s = time.perf_counter() - t0

    per_q, latencies = [], []
    max_k = max(KS)
    for q in questions:
        t = time.perf_counter()
        ranked = [doc_id for doc_id, _ in retriever.search(q.question, k=max_k)]
        latencies.append((time.perf_counter() - t) * 1000)
        gold = set(q.gold_doc_ids)
        rank = next((i for i, d in enumerate(ranked, 1) if d in gold), None)
        per_q.append(
            {
                "id": q.id,
                "gold_rank": rank,
                **{f"recall@{k}": recall_at_k(ranked, gold, k) for k in KS},
                "rr@10": reciprocal_rank(ranked, gold, 10),
                "top5": ranked[:5],
            }
        )

    latencies.sort()
    summary = {
        **{f"recall@{k}": round(mean([r[f"recall@{k}"] for r in per_q]), 4) for k in KS},
        "mrr@10": round(mean([r["rr@10"] for r in per_q]), 4),
        "latency_ms_p50": round(latencies[len(latencies) // 2], 2),
        "latency_ms_p95": round(latencies[int(len(latencies) * 0.95) - 1], 2),
        "index_seconds": round(index_s, 1),
    }
    out = {
        "retriever": name,
        "split": args.split,
        "n_questions": len(per_q),
        "n_docs": len(docs),
        "summary": summary,
        "env": {"python": platform.python_version(), "machine": platform.machine()},
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "per_question": per_q,
    }
    out_path = ROOT / "results" / f"{name}_{args.split.lower()}{name_suffix}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    print(f"\n{name} on {args.split} ({len(per_q)} questions)")
    for key, val in summary.items():
        print(f"  {key:16} {val}")
    print(f"\nsaved -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
