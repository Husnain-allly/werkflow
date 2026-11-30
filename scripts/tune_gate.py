"""Train the retrieval-confidence gate on TRAIN, then measure it on DEV.

1. Compute retrieval features for every TRAIN and DEV question (no LLM, fast).
2. Label: "good context" = answerable AND gold doc in hybrid top-3 (= what the LLM sees).
3. Fit logistic regression on TRAIN; choose the threshold on TRAIN (max balanced accuracy).
4. On DEV, combine: answer only if gate passes AND the LLM said answerable. Because the
   gate runs before the LLM, the saved DEV LLM outputs are exactly what the gated system
   would produce, so no new LLM run is needed.

Usage:
    python scripts/tune_gate.py --dev-answers results/answers_qwen3-4b-instruct_dev_prompt-v3.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from werkflow.data.techqa import load_corpus, load_questions
from werkflow.gate import FEATURES, Gate, retrieval_features
from werkflow.retrieval.bm25 import BM25Retriever
from werkflow.retrieval.hybrid import HybridRetriever
from werkflow.retrieval.vector import VectorRetriever

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "techqa"
CACHE = ROOT / "results" / "gate_features.json"


def build_features() -> list[dict]:
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    docs = load_corpus(RAW)
    bm25, vector = BM25Retriever(docs), VectorRetriever("bge-small-en")
    hybrid = HybridRetriever([bm25, vector])
    rows = []
    for q in tqdm(load_questions(RAW), unit="q"):
        top3 = {d for d, _ in hybrid.search(q.question, k=3)}
        good = (not q.is_impossible) and bool(set(q.gold_doc_ids) & top3)
        rows.append({"id": q.id, "split": q.split, "impossible": q.is_impossible, "good": good,
                     **retrieval_features(q.question, bm25, vector)})
    CACHE.write_text(json.dumps(rows, indent=1))
    return rows


def matrix(rows):
    return np.array([[r[f] for f in FEATURES] for r in rows]), np.array([r["good"] for r in rows], dtype=int)


def system_metrics(rows, answered: dict[str, bool], cited_gold: dict[str, bool]) -> dict:
    ans = [r for r in rows if not r["impossible"]]
    imp = [r for r in rows if r["impossible"]]
    given = [r for r in rows if answered[r["id"]]]
    correct = [r for r in given if cited_gold[r["id"]]]
    return {
        "answers_given": len(given),
        "answers_citing_gold": len(correct),
        "precision": round(len(correct) / len(given), 3) if given else 0.0,
        "answer_rate_answerable": round(sum(answered[r["id"]] for r in ans) / len(ans), 3),
        "abstain_rate_unanswerable": round(sum(not answered[r["id"]] for r in imp) / len(imp), 3),
        "decision_accuracy": round(sum(answered[r["id"]] != r["impossible"] for r in rows) / len(rows), 3),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dev-answers", default="results/answers_qwen3-4b-instruct_dev_prompt-v3.json")
    args = p.parse_args()

    rows = build_features()
    train = [r for r in rows if r["split"] == "TRAIN"]
    dev = [r for r in rows if r["split"] == "DEV"]
    Xtr, ytr = matrix(train)
    Xdv, ydv = matrix(dev)

    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-9
    clf = LogisticRegression(max_iter=1000).fit((Xtr - mean) / std, ytr)
    p_tr = clf.predict_proba((Xtr - mean) / std)[:, 1]
    p_dv = clf.predict_proba((Xdv - mean) / std)[:, 1]

    # Threshold chosen on TRAIN only: maximise balanced accuracy (TPR + TNR) / 2.
    grid = np.linspace(0.05, 0.95, 91)
    bal = [((p_tr >= t)[ytr == 1].mean() + (p_tr < t)[ytr == 0].mean()) / 2 for t in grid]
    threshold = float(grid[int(np.argmax(bal))])

    gate = Gate(mean.tolist(), std.tolist(), clf.coef_[0].tolist(), float(clf.intercept_[0]), threshold)
    gate.save(train_auc=round(roc_auc_score(ytr, p_tr), 3), dev_auc=round(roc_auc_score(ydv, p_dv), 3),
              trained_on="TechQA TRAIN (600 questions)")

    print(f"good-context rate  TRAIN {ytr.mean():.3f}  DEV {ydv.mean():.3f}")
    print(f"gate AUC           TRAIN {roc_auc_score(ytr, p_tr):.3f}  DEV {roc_auc_score(ydv, p_dv):.3f}")
    print(f"threshold (TRAIN)  {threshold:.2f}")
    print("coefficients (standardised):")
    for f, c in sorted(zip(FEATURES, clf.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"  {f:13} {c:+.2f}")

    # Combine with saved DEV LLM outputs.
    llm = {r["id"]: r for r in json.loads((ROOT / args.dev_answers).read_text())["per_question"]}
    cited = {i: r["cited_gold"] for i, r in llm.items()}
    passes = {r["id"]: bool(pr >= threshold) for r, pr in zip(dev, p_dv)}
    before = system_metrics(dev, {i: r["predicted_answerable"] for i, r in llm.items()}, cited)
    after = system_metrics(dev, {i: llm[i]["predicted_answerable"] and passes[i] for i in llm}, cited)
    llm_calls_saved = sum(not v for v in passes.values())

    print(f"\nDEV (310 questions), LLM alone vs gate + LLM:")
    print(f"  {'metric':28} {'LLM only':>9} {'gate+LLM':>9}")
    for k in before:
        print(f"  {k:28} {before[k]:>9} {after[k]:>9}")
    print(f"  {'LLM calls skipped':28} {0:>9} {llm_calls_saved:>9}")

    print("\nDEV sensitivity (for the README only; the threshold above was chosen on TRAIN):")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        m = system_metrics(dev, {r["id"]: llm[r["id"]]["predicted_answerable"] and pr >= t for r, pr in zip(dev, p_dv)}, cited)
        print(f"  t={t:.1f}  answers={m['answers_given']:3}  precision={m['precision']:.3f}  "
              f"answer_rate={m['answer_rate_answerable']:.3f}  abstain_unans={m['abstain_rate_unanswerable']:.3f}")

    out = {"threshold": threshold, "dev_llm_only": before, "dev_gate_plus_llm": after,
           "llm_calls_skipped": llm_calls_saved}
    (ROOT / "results" / "gate_dev.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
