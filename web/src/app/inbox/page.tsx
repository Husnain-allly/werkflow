"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { Card, ErrorBox, PageHeader, Spinner, StatusBadge } from "@/components/ui";
import { api, type TicketStats, type TicketSummary } from "@/lib/api";

const PAGE = 25;

export default function InboxPage() {
  const [tickets, setTickets] = useState<TicketSummary[] | null>(null);
  const [stats, setStats] = useState<TicketStats | null>(null);
  const [page, setPage] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.tickets(PAGE, page * PAGE).then(setTickets).catch((e) => setError(e.message));
  }, [page]);
  useEffect(() => {
    api.ticketStats().then(setStats).catch(() => setStats(null));
  }, []);

  const goTo = (p: number) => {
    setTickets(null);
    setPage(p);
  };
  const pages = stats ? Math.max(1, Math.ceil(stats.total / PAGE)) : null;

  return (
    <div className="space-y-8">
      <PageHeader eyebrow="Support inbox" title="AI drafts, human decisions.">
        Real customer questions from IBM developer forums (TechQA held-out split). Open a ticket, generate a reply
        from the documentation, then edit and approve or reject it. Every decision is logged.
      </PageHeader>

      {stats && (
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {(
            [
              ["total", "Tickets", "text-foreground"],
              ["pending", "Awaiting review", "text-warn"],
              ["approved", "Approved", "text-good"],
              ["rejected", "Rejected", "text-bad"],
            ] as const
          ).map(([k, label, color]) => (
            <div key={k} className="rounded-xl border border-border bg-surface px-4 py-3">
              <dt className="text-xs text-muted">{label}</dt>
              <dd className={`text-xl font-semibold tabular-nums tracking-tight ${color}`}>{stats[k]}</dd>
            </div>
          ))}
        </dl>
      )}

      {error && <ErrorBox message={error} />}
      <Card className="overflow-hidden p-0">
        <div className="flex items-center gap-4 border-b border-border bg-background/60 px-5 py-2.5 text-[11px] font-semibold uppercase tracking-wide text-muted">
          <span className="w-24 shrink-0">Ticket</span>
          <span className="flex-1">Subject</span>
          <span>Status</span>
        </div>
        {!tickets && !error && (
          <div className="p-5">
            <Spinner label="Loading tickets" />
          </div>
        )}
        {tickets && tickets.length === 0 && <p className="p-5 text-sm text-muted">No more tickets.</p>}
        {tickets && tickets.length > 0 && (
          <ul className="divide-y divide-border">
            {tickets.map((t) => (
              <li key={t.id}>
                <Link href={`/inbox/${t.id}`} className="group flex items-center gap-4 px-5 py-3 transition hover:bg-background">
                  <span className="w-24 shrink-0 font-mono text-xs text-muted">{t.id}</span>
                  <span className="flex-1 truncate text-sm group-hover:text-accent">{t.subject}</span>
                  <StatusBadge status={t.status} />
                </Link>
              </li>
            ))}
          </ul>
        )}
      </Card>
      <div className="flex items-center justify-between text-sm">
        <button
          onClick={() => goTo(Math.max(0, page - 1))}
          disabled={page === 0}
          className="rounded-lg border border-border bg-surface px-3 py-1.5 text-muted hover:text-foreground disabled:opacity-40"
        >
          ← Previous
        </button>
        <span className="text-muted">
          Page {page + 1}
          {pages && ` of ${pages}`}
        </span>
        <button
          onClick={() => goTo(page + 1)}
          disabled={!tickets || tickets.length < PAGE}
          className="rounded-lg border border-border bg-surface px-3 py-1.5 text-muted hover:text-foreground disabled:opacity-40"
        >
          Next →
        </button>
      </div>
    </div>
  );
}
