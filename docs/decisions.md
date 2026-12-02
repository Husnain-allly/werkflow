# Decision log

## 001: Evaluation before features
A retrieval baseline and a reproducible evaluation script come before any UI. Every later
change is reported as a before/after number on the same split.

## 002: TRAIN for tuning, DEV for reporting
TechQA IDs carry their split (`TRAIN_*`, `DEV_*`). Parameters and prompts are tuned on
TRAIN only, so the DEV numbers are not inflated by test-set tuning.

## 003: BM25 tokenizer keeps versions and codes intact
Technical questions depend on strings like `4.1.1.1`, `E42`, `WAS-8.5`. A default `\w+`
tokenizer splits these into single digits. The custom pattern keeps them as one token.
Whether this actually helps is an open experiment (compare against the default tokenizer).

## 004: bm25s instead of rank_bm25
rank_bm25 scores every document in Python per query (slow on 28k docs). bm25s uses
sparse matrices: 6 s to index, <1 ms per query.

## 005: Chunking: 200-word windows, 40-word overlap, title on every chunk
Docs are median 385 words but up to 27k; embedding models truncate around 512 tokens, so
whole-doc embeddings would ignore most of long docs. 200 words (~300 tokens) fits the model,
overlap keeps sentences that cross a boundary, and the title gives context to middle chunks.
Result: 86,670 chunks. Chunk size is an open experiment.

## 006: Document score = best chunk score
The benchmark grades documents, so chunk hits are aggregated by max. (Sum/mean are alternatives.)

## 007: First embedding model: BAAI/bge-small-en-v1.5 (local, free)
Small (33M params, 384 dims), strong on English retrieval benchmarks, fast on an M1 GPU.
multilingual-e5-small is registered for the German/English experiment later.
One table per model (`emb_<model>`) so models are compared on identical chunks.

## 008: Hybrid via Reciprocal Rank Fusion (k=60)
BM25 scores and cosine similarities live on different scales; RRF fuses ranks instead,
needs no tuning to start, and is the standard hybrid baseline.

## 009: Postgres on port 5433
A separate local Postgres already uses 5432 on the dev machine; the Docker DB is mapped
to 5433 to avoid touching it.

## 010: Cross-encoder reranking rejected (for now): it did not help on TechQA
Setup: hybrid top-30 documents -> each represented by its first 3 chunks + up to 2
vector-matched chunks -> cross-encoder scores (question, passage) -> doc = best passage.
Selected on TRAIN, as per 002.

| TRAIN | R@1 | R@5 | MRR@10 | p50 latency (M1) |
|---|---|---|---|---|
| Hybrid (all 450) | 0.471 | 0.638 | 0.543 | ~30 ms |
| + MiniLM-L6 reranker (all 450) | 0.449 | 0.640 | 0.528 | 1.4 s |
| Hybrid (first 150) | 0.427 | 0.613 | 0.508 | ~30 ms |
| + bge-reranker-base (first 150) | 0.387 | 0.613 | 0.485 | 12.7 s |

Both rerankers move the gold document up about as often as down (MiniLM: 83 better /
86 worse; bge-base: 32 / 36). Question length is not the cause (median 70 tokens, 4% > 256).
Likely causes, still to test:
1. Domain mismatch: both models are trained on MS MARCO web queries, not support forums.
2. Passage selection: BM25 scores the whole document; the reranker sees at most 5 chunks
   and may never see the part that matched.
3. Rank fusion: a pure reranker score discards the first-stage evidence.
Decision: the default pipeline stays **hybrid without reranker**. Reranking stays in the
code as an option. Revisit with (a) fusing reranker and hybrid ranks, (b) an LLM reranker,
(c) a reranker fine-tuned on TechQA TRAIN.

## 011: Answer generation: local model + prompt chosen on a 40-question TRAIN sample
Pipeline: hybrid top-3 docs -> per doc first 2 chunks + best vector chunk -> numbered
sources -> LLM answers with citations or abstains. Same 40 seeded TRAIN questions
(26 answerable, 14 unanswerable) for every variant.

| Variant | Answers answerable | Abstains on unanswerable | Decision acc. | Note |
|---|---|---|---|---|
| qwen3:4b, v1 JSON schema | 19% | 57% | 33% | worse than chance |
| qwen3:4b, v2 evidence-first JSON | 0% | 100% | 35% | empty JSON under constrained decoding |
| qwen3:4b, v3 labelled text | 0% | 100% | 35% | reasons out loud, never reaches the format (512-token cap) |
| qwen3:4b, thinking + JSON (2 questions) | correct | – | – | 85–142 s per question: too slow |
| qwen3:4b-instruct, v1 JSON | 81% | 14% | 58% | answers almost everything |
| **qwen3:4b-instruct, v3 labelled text** | **65%** | **43%** | **58%** | chosen |

Why v3 over v1 at equal accuracy: in support, a confident wrong answer costs more than
"not found". v1 answered 12/14 unanswerable questions; v3 answered 8/14.

Lessons:
1. Look at raw model output before launching batch runs (v2/v3 on qwen3:4b wasted runs).
2. Small *reasoning* models ignore format instructions; use the instruct variant, or let
   them think (too slow on an M1).
3. Forced JSON (constrained decoding) can collapse a small model to empty fields.
4. Always cap output tokens (`num_predict`): one runaway reply hit a 10-minute timeout.
5. Retrieval is the bottleneck: gold doc in context for only 58% of the sample. When it
   is, v3 answers 11/15 and cites the gold doc in 10. When it isn't, v3 still answers 6/11,
   which is the main source of wrong answers.

## 012: Retrieval-confidence gate before the LLM
Problem (011): more than half of all answers did not cite the gold document, mostly
answers to unanswerable questions (61/150) or answers from wrong documents (23/52).

Gate: logistic regression on 7 retrieval signals (`src/werkflow/gate.py`) predicting
"gold document is in the LLM's context". Trained and thresholded on TRAIN only
(threshold 0.41, max balanced accuracy). AUC: TRAIN 0.818, DEV 0.754. Strongest signal:
BM25 and vector search agreeing on the top 3 documents (`overlap_top3`).

The gate runs before the LLM, so its DEV effect is computed exactly from the saved DEV
LLM outputs (no re-run needed):

| DEV (310) | LLM only | Gate + LLM |
|---|---|---|
| Answers given | 161 | 92 |
| Answers citing the gold doc (precision) | 42.9% | 53.3% |
| Abstains on unanswerable | 59.3% | 84.0% |
| Answers on answerable | 62.5% | 42.5% |
| Answer/abstain decision accuracy | 61.0% | 62.6% |
| LLM calls skipped | 0 | 168 (54%) |

Trade-off: 20 fewer correct answers (69 -> 49) in exchange for 52 fewer wrong ones and
half the LLM calls. For support, "not found, check the manual" is cheaper than a confident
wrong answer, so the gate is on by default. The threshold is a product dial: raising it
to 0.6 on DEV gives 59.7% precision at 30.6% answer rate (sensitivity table printed by
`scripts/tune_gate.py`; not used for selection).

## 013: Fine-tuned embeddings: better ranking, not yet the app default
`scripts/finetune_embeddings.py`: bge-small-en-v1.5 fine-tuned on 365 TRAIN questions
(question -> gold chunk best matching the reference answer, plus one hard negative from
the top wrong hybrid document). CachedMultipleNegativesRankingLoss (GradCache, so a
32-example batch fits a 16 GB M1), 2 epochs, lr 2e-5, 4 minutes. Eager attention is
required: the fused MPS attention kernel has no dropout in training.

Adoption rule set in advance: improve on TRAIN-VAL (the 120 TRAIN questions held out
from fine-tuning, 85 answerable). It did (vector R@5 0.647 -> 0.671, hybrid 0.671 -> 0.694).

| DEV (160) | R@1 | R@3 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|
| Vector, base | 0.456 | 0.613 | 0.663 | 0.756 | 0.551 |
| **Vector, fine-tuned** | 0.488 | 0.637 | **0.706** | 0.775 | 0.580 |
| Hybrid, base | 0.488 | 0.675 | 0.713 | 0.788 | 0.592 |
| **Hybrid, fine-tuned** | **0.531** | 0.681 | 0.713 | **0.800** | **0.616** |

Fine-tuning helps vector search clearly (+4.4 points R@5) and puts the gold document
first more often in hybrid (+4.4 points R@1), but the LLM sees the top 3 documents, where
the gain is one question (0.675 -> 0.681). The confidence gate (012) is calibrated on
base-model scores, and re-validating the full pipeline costs a 2-hour LLM run. So the app
keeps the base model by default; `WERKFLOW_EMBEDDING=bge-small-techqa` switches it.
Next: retrain the gate on fine-tuned features and re-run the end-to-end evaluation.

## 014: MCP server is read-only
Agents get `search_documentation`, `read_document` and `answer_question`, all annotated
`readOnlyHint`. There is deliberately no tool to create, approve or send a reply: the
approval step must stay with a person in the web app, and an MCP client should not be able
to bypass it. Tested over real stdio (subprocess) and with unit tests that assert the
exact tool set.

## 015: Next.js 16 Cache Components: URL hooks inside Suspense
With Cache Components on, `usePathname`/`useParams` in a client component block
prerendering unless wrapped in `<Suspense>`. The nav and the ticket view stream in inside
Suspense (static nav fallback), so every route is still (partially) prerendered.

## 016: Exact-match check for codes/versions: tested, rejected
Suggestion (LinkedIn comment): questions naming an error code or version should abstain
unless that exact string appears in a top-3 document. `src/werkflow/identifiers.py`
extracts message codes (SQL0805N, AMQ9208E), APAR IDs (IT18432), numeric error codes
("error 1152") and versions (4.1.1.2, with boundaries so 4.1.1.1 != 4.1.1.10).
`scripts/tune_exact_match.py` picks a variant on TRAIN, then measures on DEV with the saved
LLM outputs (the check runs before the LLM, so this is exact).

TRAIN, 284 questions that pass the confidence gate:

| Variant | Blocked | Bad context blocked | Good context lost |
|---|---|---|---|
| codes | 2 | 1 | 1 |
| versions | 26 | 8 | 18 |
| any | 23 | 9 | 14 |
| both | 27 | 9 | 18 |

No variant has a positive net, so TRAIN selects "none". DEV agrees: "versions" drops
precision 0.533 -> 0.518 and loses 6 correct answers to prevent 3 wrong ones.

Why, measured on answerable questions:
- The gold technote contains the question's exact version only 41% of the time. Users write
  the version they run (5.2.0.3); the fix technote names another version or a range.
- It contains the exact code only 57% of the time, yet a top-3 document contains the code
  82% of the time: keyword search (which keeps codes intact) already pulls code matches up,
  so when retrieval is wrong the check usually still passes.
Takeaway: exact-string presence is the wrong signal for versions. A version-*aware* check
(parse "fixed in 4.1.1.3", "applies to 4.1.x") is the better follow-up.

## 017: How sure are the gate numbers? Paired bootstrap on DEV
Question raised in review: with a small held-out split, how is the threshold set, and how
much of the gain is noise? The threshold is set on TRAIN only (600 questions, max balanced
accuracy); DEV (310) is only reported. Paired bootstrap over DEV questions, 10,000
resamples, both systems scored on the same resample:

| DEV, 95% CI | LLM only | Gate + LLM | Difference |
|---|---|---|---|
| Answers citing gold doc | 0.429 [0.353, 0.506] | 0.533 [0.430, 0.634] | +0.104 [+0.038, +0.173] |
| Abstains on unanswerable | 0.593 [0.515, 0.671] | 0.840 [0.778, 0.896] | +0.247 [+0.181, +0.318] |

Single numbers are wide (+/- ~10 points), so they should be read as ranges. The paired
difference is not: it is positive in 99.9% of resamples. Precision is computed over
answers given, so the gated system's interval is wider (92 answers vs 161).

## 018: Live-demo LLM: Qwen3.8 27B on Groq, chosen on the same TRAIN sample
The laptop cannot serve visitors, so the hosted demo calls an OpenAI-compatible API
(Groq, free tier). Candidates were the Groq models available to the account; raw outputs
were checked first (lesson from 011), then the same 40-question TRAIN sample and prompt v3:

| 40 TRAIN questions | Answers answerable | Abstains on unanswerable | Decision acc. | Hit 512-token cap |
|---|---|---|---|---|
| qwen3:4b-instruct (local, 011) | 65% | 43% | 58% | 0 |
| **qwen/qwen3.8-27b (Groq)** | 73% | 36% | **60%** | 0 |
| openai/gpt-oss-120b (Groq) | 62% | 21% | 47.5% | 11 |

gpt-oss spends its hidden reasoning inside the output budget, so 11/40 replies were cut off.
Qwen3.8 27B is about as accurate as the local model and answers in ~1 s instead of ~20 s,
but abstains less on its own, so the confidence gate (012) matters even more. The published
DEV numbers stay the Qwen3 4B ones; the site says so in a banner.

## 019: Hosting: AWS Lambda (container) + Amplify, no database
Hugging Face now requires a paid plan for Docker Spaces; Render/Koyeb free tiers have 512 MB
(the API needs ~1.3 GB). On AWS (Region fixed to eu-north-1, where App Runner is not offered):
- API: Lambda container image (arm64, 3 GB) behind a public Function URL. Scales to zero, so
  it costs ~nothing at demo traffic. Vectors load from files (exact search, same DEV Recall@5
  as pgvector: 114/160) and drafts live in memory (`WERKFLOW_BACKEND=memory`).
- Trade-off accepted: a cold start takes 30-70 s (init > Lambda's 10 s on-demand limit, so
  Lambda re-runs it inside the first request). SnapStart would cut it to ~1-2 s for
  ~$8/month; rejected for now.
- Abuse limits: app-level rate limit (8/min per client, 400/day), Lambda account concurrency 10.
- Frontend: Amplify Gen 3 (free Basic plan) from `web/`; `NEXT_PUBLIC_API_URL` set per environment.
- Cold starts in practice: an EventBridge Scheduler job sends `GET /api/health` to the
  function every 5 minutes (no retries; its role may only invoke this one function), so
  visitors usually hit a warm instance. Free at this volume (~8,600 calls/month). Lambda
  still recycles instances now and then, so an occasional cold start remains.
- CORS allows only the Amplify domains and localhost. That stops other websites from using
  the API from a browser; scripts are limited by the rate limit, not by CORS.
- Git: pushes to `main` deploy production (werkflow.amplify.app); other branches deploy previews.
