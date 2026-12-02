# WerkFlow: Technical Knowledge Copilot

[![CI](https://github.com/Husnain-allly/werkflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Husnain-allly/werkflow/actions/workflows/ci.yml)

An evaluated, citation-grounded RAG system for technical support: find the right
documentation, answer with exact sources, say "I don't know" when the evidence is
missing, and draft replies that a human approves.

> Status: **v2: evaluated RAG + confidence gate + fine-tuned embeddings + web app with human-approved replies.**

**Live demo: [werkflow.amplify.app](https://werkflow.amplify.app)**: ask a technical question or review AI-drafted replies in the support inbox.

The demo runs on AWS: the Next.js frontend on Amplify (deployed on every push to `main`),
the FastAPI backend as a Lambda container with in-memory vector search, and answers from
Qwen3.8 27B via Groq ([decision 018](docs/decisions.md), [decision 019](docs/decisions.md)).
It is rate-limited, and drafts are kept in memory, so they reset now and then.

## The app

![Ask: pipeline trace, cited answer, retrieval confidence vs. the abstain threshold](docs/img/ask.png)

![Support inbox: AI draft with sources, awaiting human approval](docs/img/inbox-draft.png)

- **Ask:** cited answers from 28,481 technotes; click a source to read the original. A pipeline trace shows each step (retrieve, confidence gate, LLM), and a meter shows the retrieval confidence against the abstain threshold. Weak evidence means "not found", not a guess.
- **Support inbox:** real customer questions (TechQA DEV). WerkFlow drafts a reply from the documentation; a person edits and approves or rejects it. Every decision lands in an audit log, and decisions are final.
- **Evaluation:** the benchmark results below, live from `results/`.

**MCP server** (`python -m werkflow.mcp_server`): Claude Desktop or any MCP client can
search the knowledge base, read technotes and get cited answers. It is read-only by
design: no tool can create or approve a customer reply.

Safety by design: if retrieval or the model abstains, the draft is a fixed escalation template, so the LLM never improvises a fix. Nothing is sent without approval.

Everything in Docker (the LLM stays in Ollama on the host, since Docker on a Mac has no GPU):

```bash
docker compose --profile app up --build                # Postgres + API on :8000
```

Or run the pieces directly:

```bash
docker compose up -d                                   # Postgres + pgvector
uvicorn werkflow.api.app:app --port 8000               # API, docs at /docs
cd web && npm install && npm run dev                   # UI at http://localhost:3000
```

## Retrieval results (TechQA-RAG-Eval, DEV split, 160 answerable questions, 28,481 docs)

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 | p95 latency |
|---|---|---|---|---|---|
| BM25 (baseline) | 0.444 | 0.663 | 0.744 | 0.548 | 0.9 ms |
| Vector: bge-small-en-v1.5 (local), pgvector HNSW | 0.456 | 0.663 | 0.756 | 0.551 | 83 ms |
| **Hybrid: BM25 + vector (RRF)** (current default) | **0.488** | **0.713** | **0.788** | **0.592** | 45 ms |
| Hybrid + MiniLM cross-encoder reranker (rejected) | 0.419 | 0.688 | 0.750 | 0.533 | 4.2 s |
| Vector: bge-small **fine-tuned on TRAIN** | 0.488 | 0.706 | 0.775 | 0.580 | 48 ms |
| Hybrid with fine-tuned embeddings | **0.531** | 0.713 | **0.800** | **0.616** | 47 ms |

**Why hybrid wins:** in the top 5, BM25 and vector search each find 15 questions the other
misses (91 found by both, 39 by neither). Fusing them recovers most of both, but the
"either" ceiling is 0.756, so better fusion or a reranker is the next lever.

**Fine-tuning the embedding model** on 365 TRAIN questions (4 minutes on an M1) lifts
vector search from 0.663 to 0.706 Recall@5 and puts the right document first more often in
hybrid search ([decision 013](docs/decisions.md)).

**Negative result: off-the-shelf rerankers made it worse.** Two cross-encoders
(MiniLM-L6 and bge-reranker-base, both trained on MS MARCO web search) were selected on
TRAIN and did not beat hybrid, while adding 1.4–12.7 s per query on an M1. They move the
gold document up about as often as down. Details and hypotheses: [decision 010](docs/decisions.md).
Latency measured on an Apple M1 (embedding on MPS, Postgres in Docker).

Every later method (vector, hybrid, reranker, fine-tuned embeddings) is added as a new row.
Tuning happens on TRAIN; numbers above are from the held-out DEV split.

## End-to-end answers (DEV, all 310 questions: 160 answerable, 150 unanswerable)

Pipeline: hybrid retrieval, top 3 docs → local LLM (`qwen3:4b-instruct` via Ollama, M1,
€0) → answer with numbered citations, or "not found". Prompt and model selected on a
TRAIN sample ([decision 011](docs/decisions.md)).

| Metric | Value |
|---|---|
| Gold document in the LLM's context | 67.5% |
| Answers when the gold document is in context | 71.3% (77/108) |
| ...and cites the gold document | 69/77 |
| Abstains on unanswerable questions | 59.3% (89/150) |
| Answers despite the gold doc missing from context | 23/52 |
| Answer/abstain decision accuracy | 61.0% |
| Answers that cite the gold document | **42.9%** (69/161) |
| Token F1 vs reference, when answered | 0.306 |
| Latency p50 / p95 | 21 s / 36 s |

**Honest reading:** when retrieval finds the right document, the system usually answers
from it and cites it correctly. But fewer than half of all answers given cite the right
document: 61 come from unanswerable questions and 23 from questions where retrieval
missed. The two biggest levers are (1) retrieval recall and (2) better abstention when the
retrieved evidence is weak. A 4B local model is also a deliberate lower bound; API models
are compared next.

### Stricter "I don't know": retrieval-confidence gate

Before calling the LLM, a small classifier (trained on TRAIN) checks whether retrieval
looks trustworthy, e.g. whether BM25 and vector search agree. If not, the system abstains
instantly. Same DEV questions, same LLM outputs ([decision 012](docs/decisions.md)):

| DEV (310) | LLM only | **Gate + LLM** |
|---|---|---|
| Answers citing the gold document | 42.9% | **53.3%** |
| Abstains on unanswerable questions | 59.3% | **84.0%** |
| Answers on answerable questions | 62.5% | 42.5% |
| LLM calls skipped | 0 | **54%** |

Fewer wrong answers and half the LLM cost, at the price of answering fewer questions. The gain is not noise: a paired
bootstrap gives +10.4 points precision [95% CI +3.8, +17.3] and +24.7 points abstention
[+18.1, +31.8] ([decision 017](docs/decisions.md)).

**Tested and rejected: exact-match check for error codes and versions** ([decision 016](docs/decisions.md)).
Requiring the question's exact code or version in a top document lost more correct answers
than it saved, because the correct technote contains the user's exact version only 41% of
the time (users quote their installed version; fixes name another one).

## Benchmark

[NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval) (Apache-2.0):
910 real IBM technical-support questions (600 TRAIN / 310 DEV, 300 unanswerable) over
28,481 support documents. Each answerable question has exactly one gold document.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_techqa.py          # ~46 MB
python scripts/eval_retrieval.py --split DEV
python scripts/ask.py                      # ask your own questions (needs Docker + Ollama)
python scripts/eval_answers.py --split DEV  # end-to-end answer evaluation (~2 h on an M1)
python scripts/tune_gate.py                 # train the confidence gate on TRAIN, measure on DEV
pytest
```

Local LLM: `brew install ollama && ollama pull qwen3:4b-instruct`

Postgres + pgvector (used from step 2): `docker compose up -d`

## Layout

```
src/werkflow/
  data/        dataset loaders
  retrieval/   retrievers: bm25, vector (pgvector), hybrid (RRF), rerank (optional)
  rag.py       passage selection, prompts, grounded answer or abstain
  gate.py      retrieval-confidence gate (abstain before the LLM)
  llm.py       local LLM client (Ollama)
  drafting.py  customer reply drafts (escalation template when abstaining)
  store.py     drafts + audit log, pending -> approved/rejected state machine
  api/         FastAPI app
  mcp_server.py  read-only MCP server (search, read, answer)
web/           Next.js frontend
  eval/        metrics
scripts/       runnable experiments
results/       saved experiment outputs (JSON, per-question detail)
docs/          architecture decisions
```

## License

Code: MIT (see [LICENSE](LICENSE)). The TechQA-RAG-Eval benchmark is Apache-2.0
(NVIDIA, derived from IBM TechQA); files in `results/` include its questions and answers.
