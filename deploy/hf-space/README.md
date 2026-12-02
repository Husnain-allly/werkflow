---
title: WerkFlow API
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Evaluated, citation-grounded RAG API for technical support
---

# WerkFlow API (live demo backend)

Backend of [WerkFlow](https://github.com/Husnain-allly/werkflow): hybrid retrieval over
28,481 IBM technotes (TechQA-RAG-Eval), a retrieval-confidence gate that abstains before
the LLM, and cited answers. API docs: `/docs`.

Demo mode: no database (vectors in memory, drafts reset on restart), rate-limited, LLM via
Groq. The published evaluation numbers were measured with Qwen3 4B running locally.
