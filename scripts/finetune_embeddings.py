"""Fine-tune the embedding model on TechQA TRAIN (question -> gold chunk).

Data (TRAIN answerable questions only; DEV is never touched):
- anchor   = the question
- positive = the gold document's chunk that best overlaps the reference answer
- negative = the best-matching chunk of the top-ranked *wrong* document (hard negative)
TRAIN is split 80/20 by a fixed seed; the 20% ("train-val") decides whether the model is
adopted. Loss: CachedMultipleNegativesRankingLoss (in-batch + hard negatives, GradCache).

Usage:
    python scripts/finetune_embeddings.py            # writes models/bge-small-techqa
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import BatchSamplers
from tqdm import tqdm

from werkflow.data.techqa import load_corpus, load_questions
from werkflow.embeddings import MODELS
from werkflow.eval.answer_metrics import token_f1
from werkflow.retrieval.bm25 import BM25Retriever
from werkflow.retrieval.hybrid import HybridRetriever
from werkflow.retrieval.vector import VectorRetriever

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "techqa"
OUT = ROOT / "models" / "bge-small-techqa"
SPLIT_FILE = ROOT / "data" / "eval" / "train_split.json"
BASE = "bge-small-en"


def make_split(questions) -> dict[str, list[str]]:
    ids = sorted(q.id for q in questions if q.split == "TRAIN")
    random.Random(7).shuffle(ids)
    cut = int(len(ids) * 0.8)
    split = {"fit": sorted(ids[:cut]), "val": sorted(ids[cut:])}
    SPLIT_FILE.write_text(json.dumps(split, indent=1))
    return split


def main() -> None:
    questions = load_questions(RAW)
    split = make_split(questions)
    fit_ids = set(split["fit"])
    fit_qs = [q for q in questions if q.id in fit_ids and not q.is_impossible]
    print(f"TRAIN fit: {len(split['fit'])} questions ({len(fit_qs)} answerable) | train-val: {len(split['val'])}")

    docs = load_corpus(RAW)
    vector = VectorRetriever(BASE)
    hybrid = HybridRetriever([BM25Retriever(docs), vector])
    conn = vector.conn

    rows = []
    for q in tqdm(fit_qs, unit="q"):
        gold = set(q.gold_doc_ids)
        chunks = conn.execute("SELECT text FROM chunks WHERE doc_id = ANY(%s)", (list(gold),)).fetchall()
        if not chunks:
            continue
        positive = max((t for (t,) in chunks), key=lambda t: token_f1(t, q.answer))
        wrong = next((d for d, _ in hybrid.search(q.question, k=10) if d not in gold), None)
        negative = None
        if wrong:
            for _, doc_id, _ in vector.search_chunks(q.question, 100):
                if doc_id == wrong:
                    negative = conn.execute(
                        "SELECT c.text FROM chunks c WHERE c.doc_id = %s ORDER BY c.chunk_idx LIMIT 1", (wrong,)
                    ).fetchone()[0]
                    break
        if negative is None:
            continue
        spec = MODELS[BASE]
        rows.append({
            "anchor": spec.query_prefix + q.question,
            "positive": spec.doc_prefix + positive,
            "negative": spec.doc_prefix + negative,
        })
    print(f"{len(rows)} training triplets")

    # Eager attention: MPS's fused attention kernel has no dropout support in training.
    model = SentenceTransformer(MODELS[BASE].name, model_kwargs={"attn_implementation": "eager"})
    model.max_seq_length = 384
    args = SentenceTransformerTrainingArguments(
        output_dir=str(ROOT / "models" / "_checkpoints"),
        num_train_epochs=2,
        per_device_train_batch_size=32,
        learning_rate=2e-5,
        warmup_steps=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # duplicate texts in a batch break in-batch negatives
        save_strategy="no",
        logging_steps=5,
        seed=42,
        report_to=[],
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(rows),
        # GradCache: full 32-example batch for in-batch negatives, embedded 8 at a time (fits 16 GB).
        loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=8),
    )
    trainer.train()
    OUT.parent.mkdir(exist_ok=True)
    model.save(str(OUT))
    print(f"saved -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
