// Typed client for the WerkFlow FastAPI backend.

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Source = {
  number: number;
  doc_id: string;
  title: string;
  text: string;
  cited: boolean;
};

export type AskResponse = {
  answerable: boolean;
  answer: string;
  gated: boolean;
  confidence: number | null;
  threshold: number | null;
  check: string;
  sources: Source[];
  llm_seconds: number;
  total_seconds: number;
};

export type DraftStatus = "pending" | "approved" | "rejected";
export type TicketStatus = DraftStatus | "new";

export type TicketSummary = { id: string; subject: string; status: TicketStatus };
export type TicketStats = Record<TicketStatus | "total", number>;

export type Draft = {
  id: number;
  ticket_id: string;
  status: DraftStatus;
  draft_text: string;
  final_text: string | null;
  answerable: boolean;
  gated: boolean;
  citations: { doc_id: string; title: string }[];
  model: string;
  created_at: string;
  decided_at: string | null;
  reviewer: string | null;
  note: string | null;
};

export type TicketDetail = { id: string; subject: string; body: string; drafts: Draft[] };
export type DraftCreated = { draft: Draft; answer: AskResponse };
export type AuditEvent = { action: string; actor: string; at: string; details: Record<string, unknown> };
export type DocumentOut = { doc_id: string; title: string; text: string };

export type RetrievalRow = {
  retriever: string;
  "recall@1": number;
  "recall@5": number;
  "recall@10": number;
  "mrr@10": number;
  latency_ms_p95: number;
};
export type GateMetrics = {
  answers_given: number;
  answers_citing_gold: number;
  precision: number;
  answer_rate_answerable: number;
  abstain_rate_unanswerable: number;
  decision_accuracy: number;
};
export type EvalSummary = {
  retrieval: RetrievalRow[];
  answers: Record<string, unknown> | null;
  gate: {
    threshold: number;
    dev_llm_only: GateMetrics;
    dev_gate_plus_llm: GateMetrics;
    llm_calls_skipped: number;
  } | null;
};

export type ServerInfo = { status: string; demo: boolean; llm_model: string | null; llm_provider: "groq" | "ollama" };

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
      cache: "no-store",
    });
  } catch {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is the backend running?`);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {}
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<ServerInfo>("/api/health"),
  ask: (question: string) => request<AskResponse>("/api/ask", { method: "POST", body: JSON.stringify({ question }) }),
  tickets: (limit = 50, offset = 0) => request<TicketSummary[]>(`/api/tickets?limit=${limit}&offset=${offset}`),
  ticketStats: () => request<TicketStats>("/api/tickets/stats"),
  ticket: (id: string) => request<TicketDetail>(`/api/tickets/${encodeURIComponent(id)}`),
  createDraft: (id: string) => request<DraftCreated>(`/api/tickets/${encodeURIComponent(id)}/draft`, { method: "POST" }),
  approve: (draftId: number, reviewer: string, finalText?: string) =>
    request<Draft>(`/api/drafts/${draftId}/approve`, {
      method: "POST",
      body: JSON.stringify({ reviewer, final_text: finalText }),
    }),
  reject: (draftId: number, reviewer: string, note: string) =>
    request<Draft>(`/api/drafts/${draftId}/reject`, { method: "POST", body: JSON.stringify({ reviewer, note }) }),
  audit: (draftId: number) => request<AuditEvent[]>(`/api/drafts/${draftId}/audit`),
  document: (docId: string) => request<DocumentOut>(`/api/documents/${encodeURIComponent(docId)}`),
  evaluation: () => request<EvalSummary>("/api/eval"),
};

// One shared request for server info (nav pill + demo banner).
let infoPromise: Promise<ServerInfo | null> | null = null;
export function serverInfo(): Promise<ServerInfo | null> {
  infoPromise ??= api.health().catch(() => null);
  return infoPromise;
}

/** Human-readable model name, e.g. "llama-3.3-70b-versatile" -> "Llama 3.3 70B". */
export function modelLabel(model: string | null): string {
  if (!model) return "LLM";
  if (model.startsWith("qwen3:4b")) return "Qwen3 4B";
  const base = model.split("/").pop() ?? model;
  return base
    .replace(/-(versatile|instant|preview|instruct)$/i, "")
    .split(/[-_:]/)
    .map((w) => (/^\d+b$/i.test(w) ? w.toUpperCase() : w.charAt(0).toUpperCase() + w.slice(1)))
    .join(" ");
}
