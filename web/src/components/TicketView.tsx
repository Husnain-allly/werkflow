"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { SourceList } from "@/components/Sources";
import { Button, Card, CardTitle, ErrorBox, Spinner, StatusBadge } from "@/components/ui";
import { api, type AskResponse, type AuditEvent, type Draft, type TicketDetail } from "@/lib/api";

export function TicketView() {
  const { id } = useParams<{ id: string }>();
  const [ticket, setTicket] = useState<TicketDetail | null>(null);
  const [answer, setAnswer] = useState<AskResponse | null>(null);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    api.ticket(id).then(setTicket).catch((e) => setError(e.message));
  }, [id]);
  useEffect(load, [load]);

  async function generate() {
    setGenerating(true);
    setError(null);
    try {
      const res = await api.createDraft(id);
      setAnswer(res.answer);
      load();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setGenerating(false);
    }
  }

  if (!ticket) return error ? <ErrorBox message={error} /> : <Spinner label="Loading ticket" />;
  const latest = ticket.drafts[0];

  return (
    <div className="space-y-6">
      <Link href="/inbox" className="text-sm text-muted hover:text-foreground">← Inbox</Link>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <p className="font-mono text-xs text-muted">{ticket.id}</p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight">{ticket.subject}</h1>
        </div>
        <StatusBadge status={latest?.status ?? "new"} />
      </div>
      <Steps status={latest?.status ?? "new"} generating={generating} />

      <div className="grid items-start gap-6 lg:grid-cols-2">
        <Card>
          <CardTitle>Customer message</CardTitle>
          <p className="readable max-h-[30rem] overflow-y-auto whitespace-pre-wrap text-[15px]">{ticket.body}</p>
        </Card>

        <div className="space-y-6">
          {error && <ErrorBox message={error} />}
          {(!latest || latest.status === "rejected") && (
            <Card>
              <CardTitle>Reply draft</CardTitle>
              <p className="mb-4 text-sm text-muted">
                {latest?.status === "rejected"
                  ? "The last draft was rejected. You can generate a new one."
                  : "WerkFlow searches the documentation and drafts a reply. Nothing is sent until you approve it."}
              </p>
              {generating ? (
                <Spinner label="Searching and drafting (a few seconds; up to 40 s with a local model)" />
              ) : (
                <Button onClick={generate}>Generate draft</Button>
              )}
            </Card>
          )}
          {latest && <DraftCard key={latest.id} draft={latest} onDecided={load} />}
          {answer && answer.sources.length > 0 && (
            <Card>
              <CardTitle>Evidence used</CardTitle>
              <SourceList sources={answer.sources} />
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function DraftCard({ draft, onDecided }: { draft: Draft; onDecided: () => void }) {
  const [text, setText] = useState(draft.final_text ?? draft.draft_text);
  const [reviewer, setReviewer] = useState("");
  const [note, setNote] = useState("");
  const [rejecting, setRejecting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [audit, setAudit] = useState<AuditEvent[] | null>(null);
  const pending = draft.status === "pending";

  useEffect(() => {
    api.audit(draft.id).then(setAudit).catch(() => setAudit([]));
  }, [draft.id, draft.status]);

  async function decide(kind: "approve" | "reject") {
    setBusy(true);
    setError(null);
    try {
      if (kind === "approve") await api.approve(draft.id, reviewer.trim(), text);
      else await api.reject(draft.id, reviewer.trim(), note.trim());
      onDecided();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardTitle aside={<StatusBadge status={draft.status} />}>Reply draft #{draft.id}</CardTitle>

      {!draft.answerable && (
        <p className="mb-3 rounded-lg border border-warn/30 bg-warn-soft px-3 py-2 text-xs text-warn">
          No documented answer was found{draft.gated ? " (search confidence too low)" : ""}, so this is an escalation
          template, not AI-written advice.
        </p>
      )}

      <label htmlFor={`draft-${draft.id}`} className="sr-only">Reply text</label>
      <textarea
        id={`draft-${draft.id}`}
        value={text}
        onChange={(e) => setText(e.target.value)}
        readOnly={!pending}
        rows={12}
        className="w-full resize-y rounded-lg border border-border bg-background p-3.5 text-[15px] leading-7 outline-none focus:border-accent read-only:opacity-80"
      />
      {draft.citations.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs text-muted">
          Based on
          {draft.citations.map((c) => (
            <span key={c.doc_id} title={c.title} className="rounded-md bg-background px-1.5 py-0.5 font-mono text-[11px]">
              {c.doc_id}
            </span>
          ))}
        </div>
      )}

      {pending && (
        <div className="mt-4 space-y-3 border-t border-border pt-4">
          <div>
            <label htmlFor="reviewer" className="mb-1 block text-xs font-medium">Your name (reviewer)</label>
            <input
              id="reviewer"
              value={reviewer}
              onChange={(e) => setReviewer(e.target.value)}
              className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm outline-none focus:border-accent"
            />
          </div>
          {rejecting && (
            <div>
              <label htmlFor="note" className="mb-1 block text-xs font-medium">Why is this draft wrong?</label>
              <input
                id="note"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="e.g. wrong product version"
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm outline-none focus:border-accent"
              />
            </div>
          )}
          {error && <ErrorBox message={error} />}
          <div className="flex flex-wrap gap-2">
            {!rejecting ? (
              <>
                <Button onClick={() => decide("approve")} disabled={busy || !reviewer.trim() || !text.trim()}>
                  {text !== draft.draft_text ? "Approve edited reply" : "Approve reply"}
                </Button>
                <Button variant="danger" onClick={() => setRejecting(true)} disabled={busy}>
                  Reject
                </Button>
              </>
            ) : (
              <>
                <Button variant="danger" onClick={() => decide("reject")} disabled={busy || !reviewer.trim() || !note.trim()}>
                  Confirm rejection
                </Button>
                <Button variant="secondary" onClick={() => setRejecting(false)} disabled={busy}>
                  Cancel
                </Button>
              </>
            )}
          </div>
        </div>
      )}

      {!pending && (
        <p className="mt-3 text-xs text-muted">
          {draft.status === "approved" ? "Approved" : "Rejected"} by {draft.reviewer}
          {draft.decided_at && ` on ${new Date(draft.decided_at).toLocaleString()}`}
          {draft.note && `: “${draft.note}”`}
        </p>
      )}

      {audit && audit.length > 0 && (
        <details className="mt-4 text-xs">
          <summary className="cursor-pointer text-muted">Audit trail ({audit.length})</summary>
          <ol className="mt-2 space-y-1">
            {audit.map((e, i) => (
              <li key={i} className="flex gap-3">
                <span className="font-mono text-muted">{new Date(e.at).toLocaleString()}</span>
                <span className="font-medium">{e.action}</span>
                <span className="text-muted">by {e.actor}</span>
              </li>
            ))}
          </ol>
        </details>
      )}
    </Card>
  );
}

const STEP_LABELS = ["Customer question", "AI draft", "Human review", "Decision"];

function Steps({ status, generating }: { status: string; generating: boolean }) {
  // Index of the current step.
  const current = generating ? 1 : { new: 1, rejected: 1, pending: 2, approved: 3 }[status] ?? 1;
  const doneAll = status === "approved";
  return (
    <ol className="flex flex-wrap items-center gap-x-3 gap-y-2 text-xs" aria-label="Ticket progress">
      {STEP_LABELS.map((label, i) => {
        const done = i < current || doneAll;
        const active = i === current && !doneAll;
        return (
          <li key={label} className="flex items-center gap-3">
            <span
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 font-medium ${
                done
                  ? "border-accent bg-accent-soft text-accent"
                  : active
                    ? "border-accent text-foreground"
                    : "border-border text-muted"
              }`}
              aria-current={active ? "step" : undefined}
            >
              <span className="font-mono">{done ? "✓" : i + 1}</span>
              {label}
            </span>
            {i < STEP_LABELS.length - 1 && <span className="h-px w-6 bg-border" aria-hidden />}
          </li>
        );
      })}
    </ol>
  );
}
