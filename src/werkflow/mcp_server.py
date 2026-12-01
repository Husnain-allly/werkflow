"""MCP server: lets any MCP client (Claude Desktop, IDE agents, ...) use WerkFlow's knowledge base.

Read-only by design. Agents can search, read documents and ask for a cited answer, but
there is no tool to create, approve or send a customer reply; that stays with a human in
the web app.

Run (stdio):  python -m werkflow.mcp_server
Claude Desktop config:
    {"mcpServers": {"werkflow": {"command": "/path/to/werkflow/.venv/bin/python",
                                  "args": ["-m", "werkflow.mcp_server"]}}}
"""

from __future__ import annotations

from collections.abc import Callable

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

MAX_DOC_CHARS = 20_000
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def build_server(get_services: Callable) -> MCPServer:
    """`get_services` returns a werkflow.api.services.Services (built lazily on first call)."""
    server = MCPServer(
        name="werkflow",
        title="WerkFlow technical knowledge base",
        instructions=(
            "Search 28,481 IBM technical support documents (technotes). Use search_documentation to find "
            "candidates, read_document to read one in full, and answer_question for a cited answer that "
            "abstains when the evidence is weak. Always cite technote IDs."
        ),
    )

    @server.tool(annotations=READ_ONLY)
    def search_documentation(query: str, k: int = 5) -> list[dict]:
        """Hybrid (keyword + semantic) search. Returns the top-k technotes with title and a snippet."""
        svc = get_services()
        k = max(1, min(k, 20))
        results = svc.rag.retriever.search(query, k=k)
        return [
            {
                "doc_id": doc_id,
                "title": svc.document_title(doc_id),
                "score": round(score, 4),
                "snippet": " ".join(svc.documents[doc_id].split()[:60]),
            }
            for doc_id, score in results
        ]

    @server.tool(annotations=READ_ONLY)
    def read_document(doc_id: str) -> dict:
        """Full text of one technote by ID (e.g. 'swg21996508')."""
        svc = get_services()
        text = svc.documents.get(doc_id)
        if text is None:
            return {"error": f"unknown document id: {doc_id}"}
        truncated = len(text) > MAX_DOC_CHARS
        return {"doc_id": doc_id, "title": svc.document_title(doc_id), "text": text[:MAX_DOC_CHARS], "truncated": truncated}

    @server.tool(annotations=READ_ONLY)
    def answer_question(question: str) -> dict:
        """Grounded answer with cited technotes. Returns answerable=false instead of guessing."""
        svc = get_services()
        out = svc.rag.answer(question)
        return {
            "answerable": out.answerable,
            "answer": out.answer,
            "cited_documents": [{"doc_id": d, "title": svc.document_title(d)} for d in out.cited_doc_ids],
            "search_confidence": None if out.gate_probability is None else round(out.gate_probability, 3),
            "abstained_before_llm": out.gated,
        }

    return server


def _lazy_services():
    cache = {}

    def get():
        if "svc" not in cache:
            from werkflow.api.services import build_services

            cache["svc"] = build_services()
        return cache["svc"]

    return get


def main() -> None:
    build_server(_lazy_services()).run("stdio")


if __name__ == "__main__":
    main()
