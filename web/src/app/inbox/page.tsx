"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { Card, ErrorBox, Spinner, StatusBadge } from "@/components/ui";
import { api, type TicketSummary } from "@/lib/api";

const PAGE = 25;

export default function InboxPage() {
  const [tickets, setTickets] = useState<TicketSummary[] | null>(null);
  const [page, setPage] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.tickets(PAGE, page * PAGE).then(setTickets).catch((e) => setError(e.message));
  }, [page]);

  const goTo = (p: number) => {
    setTickets(null);
    setPage(p);
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Support inbox</h1>
        <p className="mt-1 text-sm text-muted">
          Real customer questions from IBM developer forums (TechQA held-out split). Open a ticket to generate a
          reply draft, then review, edit and approve it.
        </p>
      </div>
      {error && <ErrorBox message={error} />}
      <Card className="p-0">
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
                <Link href={`/inbox/${t.id}`} className="flex items-center gap-4 px-5 py-3 hover:bg-background">
                  <span className="w-24 shrink-0 font-mono text-xs text-muted">{t.id}</span>
                  <span className="flex-1 truncate text-sm">{t.subject}</span>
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
          className="text-muted hover:text-foreground disabled:opacity-40"
        >
          ← Previous
        </button>
        <span className="text-muted">Page {page + 1}</span>
        <button
          onClick={() => goTo(page + 1)}
          disabled={!tickets || tickets.length < PAGE}
          className="text-muted hover:text-foreground disabled:opacity-40"
        >
          Next →
        </button>
      </div>
    </div>
  );
}
