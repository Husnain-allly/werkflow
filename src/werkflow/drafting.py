"""Turn a grounded RAG answer into a customer-facing reply draft (always human-reviewed).

Safety rules:
- The draft is written ONLY from the verified answer and the cited sources.
- If the pipeline abstained, no LLM is called: a fixed escalation template is used, so the
  model can never "fill the gap" with an invented fix.
- The draft starts as `pending`; nothing is sent until a person approves it (see store.py).
"""

from __future__ import annotations

from werkflow.rag import RagAnswer

DRAFT_SYSTEM = """You write replies to customers for a technical support team.

Rules:
- Use ONLY the verified answer and the sources provided. Do not add commands, versions, links or steps that are not in them.
- Be polite, concise and practical. Use short numbered steps when the answer contains steps.
- Mention the reference document IDs you used, e.g. "(see technote swg21996508)".
- Do not promise anything the sources do not state.
- Output only the reply body. No subject line, no signature placeholder."""

ESCALATION_TEMPLATE = (
    "Hello,\n\n"
    "Thank you for your message. We could not find a documented solution for this issue in our "
    "knowledge base, so we have forwarded your request to a specialist, who will get back to you.\n\n"
    "To speed this up, please reply with the exact product version, the full error message and "
    "any recent changes to your environment.\n\n"
    "Best regards"
)


def build_draft_prompt(customer_message: str, answer: RagAnswer) -> str:
    cited = [p for p in answer.passages if p.doc_id in answer.cited_doc_ids] or answer.passages
    sources = "\n\n".join(f"[{p.number}] (technote {p.doc_id})\n{p.text}" for p in cited)
    return (
        f"CUSTOMER MESSAGE:\n{customer_message.strip()}\n\n"
        f"VERIFIED ANSWER:\n{answer.answer}\n\n"
        f"SOURCES:\n{sources}\n\n"
        "Write the reply."
    )


def draft_reply(llm, customer_message: str, answer: RagAnswer) -> tuple[str, bool]:
    """Return (draft_text, used_llm)."""
    if not answer.answerable:
        return ESCALATION_TEMPLATE, False
    res = llm.chat_text(DRAFT_SYSTEM, build_draft_prompt(customer_message, answer))
    text = res.data["text"].strip()
    return (text or ESCALATION_TEMPLATE), bool(text)
