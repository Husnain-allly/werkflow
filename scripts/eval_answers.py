"""End-to-end evaluation: answers, citations and abstention on TechQA.

Usage:
    python scripts/eval_answers.py --split TRAIN --limit 40     # quick prompt check
    python scripts/eval_answers.py --split DEV                  # report numbers

Answerable AND unanswerable questions are both used, so abstention is measured.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from werkflow.data.techqa import load_corpus, load_questions
from werkflow.eval.answer_metrics import token_f1
from werkflow.eval.metrics import mean
from werkflow.llm import OllamaLLM, OpenAICompatLLM
from werkflow.rag import RagAnswer, RagPipeline
from werkflow.retrieval.bm25 import BM25Retriever
from werkflow.retrieval.hybrid import HybridRetriever
from werkflow.retrieval.vector import VectorRetriever

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "techqa"


def pct(xs):
    xs = sorted(xs)
    return {"p50": round(xs[len(xs) // 2], 2), "p95": round(xs[max(int(len(xs) * 0.95) - 1, 0)], 2)} if xs else {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["TRAIN", "DEV"], default="DEV")
    p.add_argument("--limit", type=int, default=0, help="random sample of N questions (seeded)")
    p.add_argument("--llm", default="qwen3:4b-instruct")
    p.add_argument("--provider", choices=["ollama", "groq"], default="ollama", help="groq reads GROQ_API_KEY from env or .env")
    p.add_argument("--top-docs", type=int, default=3)
    p.add_argument("--prompt", default="v3", choices=["v1", "v2", "v3"])
    p.add_argument("--tag", default="", help="label for this run, e.g. prompt-v2")
    args = p.parse_args()

    questions = [q for q in load_questions(RAW) if q.split == args.split]
    if args.limit:
        questions = random.Random(42).sample(questions, args.limit)

    docs = load_corpus(RAW)
    vector = VectorRetriever("bge-small-en")
    if args.provider == "groq":
        from deploy_hf_space import read_env_key  # same .env reader as the deploy script

        llm = OpenAICompatLLM(args.llm, read_env_key("GROQ_API_KEY") or "")
    else:
        llm = OllamaLLM(args.llm)
    rag = RagPipeline(
        HybridRetriever([BM25Retriever(docs), vector]), vector, llm, top_docs=args.top_docs,
        prompt=args.prompt,
    )

    rows = []
    for q in tqdm(questions, unit="q"):
        t0 = time.perf_counter()
        try:
            out = rag.answer(q.question)
            error = None
        except Exception as e:  # one failure must not kill a 40-minute run
            out, error = RagAnswer(False, "", [], []), f"{type(e).__name__}: {e}"[:200]
        gold = set(q.gold_doc_ids)
        context_docs = list(dict.fromkeys(p.doc_id for p in out.passages))
        rows.append(
            {
                "id": q.id,
                "error": error,
                "is_impossible": q.is_impossible,
                "predicted_answerable": out.answerable,
                "gold_in_context": bool(gold & set(context_docs)),
                "cited_gold": bool(gold & set(out.cited_doc_ids)),
                "n_cited": len(out.cited_doc_ids),
                "cited_precision": (
                    len(gold & set(out.cited_doc_ids)) / len(out.cited_doc_ids) if out.cited_doc_ids else None
                ),
                "invalid_citations": out.invalid_citations,
                "f1": token_f1(out.answer, q.answer) if not q.is_impossible else None,
                "answer": out.answer,
                "evidence": out.evidence,
                "reference": q.answer,
                "context_docs": context_docs,
                "cited_docs": out.cited_doc_ids,
                "gold_docs": list(gold),
                "prompt_tokens": out.prompt_tokens,
                "output_tokens": out.output_tokens,
                "seconds": round(time.perf_counter() - t0, 2),
            }
        )

    ans = [r for r in rows if not r["is_impossible"]]
    imp = [r for r in rows if r["is_impossible"]]
    answered = [r for r in ans if r["predicted_answerable"]]
    with_gold = [r for r in ans if r["gold_in_context"]]
    summary = {
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(imp),
        # Abstention
        "answer_rate_on_answerable": round(mean([r["predicted_answerable"] for r in ans]), 4),
        "abstain_rate_on_unanswerable": round(mean([not r["predicted_answerable"] for r in imp]), 4),
        "answerable_decision_accuracy": round(
            mean([r["predicted_answerable"] != r["is_impossible"] for r in rows]), 4
        ),
        # Retrieval ceiling and citations
        "gold_in_context_rate": round(mean([r["gold_in_context"] for r in ans]), 4),
        "answer_rate_when_gold_in_context": round(mean([r["predicted_answerable"] for r in with_gold]), 4),
        "cites_gold_when_answered": round(mean([r["cited_gold"] for r in answered]), 4),
        "citation_precision_when_answered": round(
            mean([r["cited_precision"] for r in answered if r["cited_precision"] is not None]), 4
        ),
        "errors": sum(1 for r in rows if r["error"]),
        "hit_length_cap": sum(1 for r in rows if r["output_tokens"] >= 512),
        "invalid_citation_answers": sum(1 for r in rows if r["invalid_citations"]),
        # Answer text (TechQA-style token F1; 0 when the system abstains)
        "token_f1_answerable": round(mean([r["f1"] for r in ans]), 4),
        "token_f1_when_answered": round(mean([r["f1"] for r in answered]), 4),
        # Cost / speed (local model: cost = 0 EUR, tokens reported for API comparison later)
        "seconds": pct([r["seconds"] for r in rows]),
        "prompt_tokens_mean": round(mean([r["prompt_tokens"] for r in rows])),
        "output_tokens_mean": round(mean([r["output_tokens"] for r in rows])),
    }

    name = f"answers_{args.llm.replace(':', '-').replace('/', '-')}_{args.split.lower()}"
    if args.limit:
        name += f"_sample{args.limit}"
    if args.tag:
        name += f"_{args.tag}"
    out_path = ROOT / "results" / f"{name}.json"
    out_path.write_text(
        json.dumps(
            {
                "llm": args.llm,
                "retriever": "hybrid-bge-small-en",
                "top_docs": args.top_docs,
                "prompt": args.prompt,
                "split": args.split,
                "summary": summary,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "per_question": rows,
            },
            indent=2,
        )
    )
    print()
    for k, v in summary.items():
        print(f"  {k:36} {v}")
    print(f"\nsaved -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
