"""WerkFlow HTTP API.

Run:  uvicorn werkflow.api.app:app --port 8000   (needs Docker DB + Ollama)
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

import requests
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from werkflow.api.ratelimit import from_env as rate_limiter_from_env
from werkflow.api.services import Services, build_services, load_eval_summary
from werkflow.drafting import draft_reply
from werkflow.store import DraftStateError


# ---------- schemas ----------
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)


class Source(BaseModel):
    number: int
    doc_id: str
    title: str
    text: str
    cited: bool


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    gated: bool
    confidence: float | None
    threshold: float | None  # confidence gate threshold (abstain below it)
    check: str
    sources: list[Source]
    llm_seconds: float
    total_seconds: float


class TicketSummary(BaseModel):
    id: str
    subject: str
    status: str  # "new" | "pending" | "approved" | "rejected"


class DraftOut(BaseModel):
    id: int
    ticket_id: str
    status: str
    draft_text: str
    final_text: str | None
    answerable: bool
    gated: bool
    citations: list[dict]
    model: str
    created_at: str
    decided_at: str | None
    reviewer: str | None
    note: str | None


class TicketDetail(BaseModel):
    id: str
    subject: str
    body: str
    drafts: list[DraftOut]


class DraftCreated(BaseModel):
    draft: DraftOut
    answer: AskResponse


class ApproveRequest(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    final_text: str | None = Field(default=None, max_length=20000)


class RejectRequest(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    note: str = Field(min_length=1, max_length=2000)


class DocumentOut(BaseModel):
    doc_id: str
    title: str
    text: str


# ---------- helpers ----------
def draft_out(d) -> DraftOut:
    return DraftOut(
        **{k: getattr(d, k) for k in ("id", "ticket_id", "status", "draft_text", "final_text", "answerable",
                                       "gated", "citations", "model", "reviewer", "note")},
        created_at=d.created_at.isoformat(),
        decided_at=d.decided_at.isoformat() if d.decided_at else None,
    )


def run_ask(svc: Services, question: str) -> tuple[AskResponse, object]:
    t0 = time.perf_counter()
    out = svc.rag.answer(question)
    sources = [
        Source(number=p.number, doc_id=p.doc_id, title=svc.document_title(p.doc_id), text=p.text,
               cited=p.doc_id in out.cited_doc_ids)
        for p in out.passages
    ]
    resp = AskResponse(
        answerable=out.answerable, answer=out.answer, gated=out.gated, confidence=out.gate_probability,
        threshold=getattr(getattr(svc.rag, "gate", None), "threshold", None), check=out.evidence, sources=sources, llm_seconds=round(out.llm_seconds, 2),
        total_seconds=round(time.perf_counter() - t0, 2),
    )
    return resp, out


# ---------- app ----------
def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(os.environ.get("WERKFLOW_EMBEDDING", "bge-small-en"))
        yield

    app = FastAPI(title="WerkFlow API", version="0.2.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.environ.get("WERKFLOW_CORS", "http://localhost:3000").split(","),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def svc(request: Request) -> Services:
        return request.app.state.services

    limiter = rate_limiter_from_env(os.environ.get("WERKFLOW_RATE_LIMIT"), os.environ.get("WERKFLOW_DAILY_LIMIT"))

    def rate_limited(request: Request) -> None:
        """Applied to endpoints that may call the LLM."""
        if limiter is None:
            return
        fwd = request.headers.get("x-forwarded-for", "")
        client = fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")
        message = limiter.check(client)
        if message:
            raise HTTPException(429, message)

    @app.exception_handler(requests.RequestException)
    def llm_unavailable(request: Request, exc: requests.RequestException):
        # The LLM provider failed (quota, outage, Ollama not running): say so instead of a bare 500.
        return JSONResponse(status_code=503, content={"detail": "The language model is not available right now. Please try again in a minute."})

    @app.get("/api/health")
    def health(request: Request):
        llm = getattr(getattr(request.app.state, "services", None), "llm", None)
        return {
            "status": "ok",
            "demo": os.environ.get("WERKFLOW_DEMO", "") == "1",
            "llm_model": getattr(llm, "model", None),
            "llm_provider": "groq" if type(llm).__name__ == "OpenAICompatLLM" else "ollama",
        }

    @app.post("/api/ask", response_model=AskResponse, dependencies=[Depends(rate_limited)])
    def ask(req: AskRequest, s: Services = Depends(svc)):
        return run_ask(s, req.question)[0]

    @app.get("/api/tickets/stats")
    def ticket_stats(s: Services = Depends(svc)):
        status = s.store.latest_status()
        counts = {"total": len(s.tickets), "new": 0, "pending": 0, "approved": 0, "rejected": 0}
        for tid in s.tickets:
            counts[status.get(tid, "new")] += 1
        return counts

    @app.get("/api/tickets", response_model=list[TicketSummary])
    def tickets(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0), s: Services = Depends(svc)):
        status = s.store.latest_status()
        items = list(s.tickets.values())[offset : offset + limit]
        return [TicketSummary(id=t.id, subject=t.subject, status=status.get(t.id, "new")) for t in items]

    @app.get("/api/tickets/{ticket_id}", response_model=TicketDetail)
    def ticket(ticket_id: str, s: Services = Depends(svc)):
        t = s.tickets.get(ticket_id)
        if t is None:
            raise HTTPException(404, "ticket not found")
        return TicketDetail(id=t.id, subject=t.subject, body=t.body, drafts=[draft_out(d) for d in s.store.for_ticket(t.id)])

    @app.post("/api/tickets/{ticket_id}/draft", response_model=DraftCreated, dependencies=[Depends(rate_limited)])
    def create_draft(ticket_id: str, s: Services = Depends(svc)):
        t = s.tickets.get(ticket_id)
        if t is None:
            raise HTTPException(404, "ticket not found")
        resp, out = run_ask(s, t.body)
        text, _ = draft_reply(s.llm, t.body, out)
        citations = [{"doc_id": d, "title": s.document_title(d)} for d in out.cited_doc_ids]
        d = s.store.create(t.id, text, out.answerable, out.gated, citations, getattr(s.llm, "model", "unknown"))
        return DraftCreated(draft=draft_out(d), answer=resp)

    @app.post("/api/drafts/{draft_id}/approve", response_model=DraftOut)
    def approve(draft_id: int, req: ApproveRequest, s: Services = Depends(svc)):
        try:
            return draft_out(s.store.approve(draft_id, req.reviewer, req.final_text))
        except KeyError:
            raise HTTPException(404, "draft not found")
        except DraftStateError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/drafts/{draft_id}/reject", response_model=DraftOut)
    def reject(draft_id: int, req: RejectRequest, s: Services = Depends(svc)):
        try:
            return draft_out(s.store.reject(draft_id, req.reviewer, req.note))
        except KeyError:
            raise HTTPException(404, "draft not found")
        except DraftStateError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/drafts/{draft_id}/audit")
    def audit(draft_id: int, s: Services = Depends(svc)):
        if s.store.get(draft_id) is None:
            raise HTTPException(404, "draft not found")
        return s.store.audit_trail(draft_id)

    @app.get("/api/documents/{doc_id}", response_model=DocumentOut)
    def document(doc_id: str, s: Services = Depends(svc)):
        text = s.documents.get(doc_id)
        if text is None:
            raise HTTPException(404, "document not found")
        return DocumentOut(doc_id=doc_id, title=s.document_title(doc_id), text=text)

    @app.get("/api/eval")
    def evaluation():
        return load_eval_summary()

    return app


app = create_app()
