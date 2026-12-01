"""Exact-match check for error codes / versions: choose the variant on TRAIN, measure on DEV.

Idea (from a LinkedIn comment): how-to questions can survive partial evidence, but a
question naming an exact code or version should abstain unless that exact string appears
in a top retrieved document.

1. For every question: identifiers in the question; hybrid top-3 docs (what the LLM sees).
2. TRAIN (no LLM needed): among questions the confidence gate lets through, how many
   "bad context" questions (gold doc not in top 3, or unanswerable) does each variant block,
   and how many "good context" ones does it wrongly block? Pick the best net variant.
3. DEV: apply gate + chosen variant to the saved LLM outputs (the check runs before the
   LLM, so this is exactly what the system would answer).

Usage: python scripts/tune_exact_match.py
"""

from __future__ import annotations

import json
from pathlib import Path

from tqdm import tqdm

from werkflow.data.techqa import load_corpus, load_questions
from werkflow.gate import FEATURES, Gate
from werkflow.identifiers import check, extract
from werkflow.retrieval.bm25 import BM25Retriever
from werkflow.retrieval.hybrid import HybridRetriever
from werkflow.retrieval.vector import VectorRetriever

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "techqa"
CACHE = ROOT / "results" / "exact_match_top3.json"
DEV_ANSWERS = ROOT / "results" / "answers_qwen3-4b-instruct_dev_prompt-v3.json"
MODES = ["none", "codes", "versions", "any", "both"]


def top3() -> dict[str, list[str]]:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    docs = load_corpus(RAW)
    hybrid = HybridRetriever([BM25Retriever(docs), VectorRetriever("bge-small-en")])
    out = {q.id: [d for d, _ in hybrid.search(q.question, k=3)] for q in tqdm(load_questions(RAW), unit="q")}
    CACHE.write_text(json.dumps(out))
    return out


def main() -> None:
    questions = {q.id: q for q in load_questions(RAW)}
    docs = {d.id: d.text for d in load_corpus(RAW)}
    tops = top3()
    gate = Gate.load()
    feats = {r["id"]: r for r in json.loads((ROOT / "results" / "gate_features.json").read_text())}

    rows = []
    for qid, q in questions.items():
        ids = extract(q.question)
        texts = [docs[d] for d in tops[qid]]
        rows.append({
            "id": qid, "split": q.split, "impossible": q.is_impossible, "good": feats[qid]["good"],
            "gate": gate.passes({f: feats[qid][f] for f in FEATURES}),
            "has_code": bool(ids.codes), "has_version": bool(ids.versions),
            **{m: (True if m == "none" else check(ids, texts, m)) for m in MODES},
        })

    for split in ("TRAIN", "DEV"):
        r = [x for x in rows if x["split"] == split]
        print(f"{split}: {len(r)} questions | with code {sum(x['has_code'] for x in r)} | "
              f"with version {sum(x['has_version'] for x in r)} | "
              f"with either {sum(x['has_code'] or x['has_version'] for x in r)}")

    # TRAIN selection on retrieval-level outcome, among questions the gate already passes.
    train = [x for x in rows if x["split"] == "TRAIN" and x["gate"]]
    print(f"\nTRAIN, {len(train)} questions passing the gate ({sum(x['good'] for x in train)} with good context):")
    print(f"  {'mode':9} {'blocked':>8} {'bad blocked':>12} {'good lost':>10} {'net':>5}")
    best, best_net = "none", 0
    for m in MODES[1:]:
        blocked = [x for x in train if not x[m]]
        bad = sum(not x["good"] for x in blocked)
        good = sum(x["good"] for x in blocked)
        print(f"  {m:9} {len(blocked):>8} {bad:>12} {good:>10} {bad - good:>5}")
        if bad - good > best_net:
            best, best_net = m, bad - good
    print(f"chosen on TRAIN: {best}")

    # DEV end-to-end with saved LLM outputs.
    llm = {r["id"]: r for r in json.loads(DEV_ANSWERS.read_text())["per_question"]}
    dev = [x for x in rows if x["split"] == "DEV"]

    def metrics(answered: dict[str, bool]) -> dict:
        ans = [x for x in dev if not x["impossible"]]
        imp = [x for x in dev if x["impossible"]]
        given = [x for x in dev if answered[x["id"]]]
        correct = [x for x in given if llm[x["id"]]["cited_gold"]]
        return {
            "answers_given": len(given),
            "answers_citing_gold": len(correct),
            "wrong_or_unsupported": len(given) - len(correct),
            "precision": round(len(correct) / len(given), 3) if given else 0.0,
            "answer_rate_answerable": round(sum(answered[x["id"]] for x in ans) / len(ans), 3),
            "abstain_rate_unanswerable": round(sum(not answered[x["id"]] for x in imp) / len(imp), 3),
        }

    llm_only = metrics({x["id"]: llm[x["id"]]["predicted_answerable"] for x in dev})
    gated = metrics({x["id"]: llm[x["id"]]["predicted_answerable"] and x["gate"] for x in dev})
    gated_em = metrics({x["id"]: llm[x["id"]]["predicted_answerable"] and x["gate"] and x[best] for x in dev})
    print(f"\nDEV (310 questions):")
    print(f"  {'metric':28} {'LLM only':>9} {'gate':>9} {'gate+EM':>9}")
    for k in llm_only:
        print(f"  {k:28} {llm_only[k]:>9} {gated[k]:>9} {gated_em[k]:>9}")

    # Effect on the subset the rule targets.
    sub = [x for x in dev if x["has_code"] or x["has_version"]]
    newly_blocked = [x for x in sub if x["gate"] and llm[x["id"]]["predicted_answerable"] and not x[best]]
    print(f"\nDEV questions with a code/version: {len(sub)}; answers newly blocked by '{best}': {len(newly_blocked)} "
          f"(of which correct: {sum(llm[x['id']]['cited_gold'] for x in newly_blocked)})")
    for m in MODES[1:]:
        print(f"  DEV sensitivity {m:9}", metrics({x["id"]: llm[x["id"]]["predicted_answerable"] and x["gate"] and x[m] for x in dev}))

    (ROOT / "results" / "exact_match_dev.json").write_text(json.dumps(
        {"chosen_mode": best, "dev_llm_only": llm_only, "dev_gate": gated, "dev_gate_exact_match": gated_em}, indent=2))


if __name__ == "__main__":
    main()
