"use client";

import { useEffect, useState } from "react";
import { api, type DocumentOut, type Source } from "@/lib/api";
import { ErrorBox, Spinner, readableTitle } from "./ui";

export function SourceList({ sources }: { sources: Source[] }) {
  const [open, setOpen] = useState<string | null>(null);
  if (!sources.length) return null;
  // One row per document (a document can contribute several passages).
  const docs = sources.filter((s, i) => sources.findIndex((x) => x.doc_id === s.doc_id) === i);
  return (
    <>
      <ul className="-mx-2 space-y-1">
        {docs.map((s) => (
          <li key={s.doc_id}>
            <button
              onClick={() => setOpen(s.doc_id)}
              className="flex w-full items-start gap-3 rounded-xl px-2 py-2.5 text-left transition hover:bg-background"
            >
              <span className="mt-0.5 grid min-w-7 place-items-center rounded-md bg-background px-1.5 py-0.5 font-mono text-[11px] text-muted">
                {sources.filter((x) => x.doc_id === s.doc_id).map((x) => x.number).join(",")}
              </span>
              <span className="flex-1">
                <span className="block text-sm font-medium leading-snug" title={s.title}>{readableTitle(s.title)}</span>
                <span className="font-mono text-xs text-muted">{s.doc_id}</span>
              </span>
              {s.cited && (
                <span className="shrink-0 rounded-full bg-good-soft px-2 py-0.5 text-[11px] font-semibold text-good">Cited</span>
              )}
            </button>
          </li>
        ))}
      </ul>
      {open && <DocumentDrawer docId={open} onClose={() => setOpen(null)} />}
    </>
  );
}

function DocumentDrawer({ docId, onClose }: { docId: string; onClose: () => void }) {
  const [doc, setDoc] = useState<DocumentOut | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.document(docId).then(setDoc).catch((e) => setError(e.message));
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [docId, onClose]);

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40 backdrop-blur-[2px]" onClick={onClose}>
      <aside
        role="dialog"
        aria-modal="true"
        aria-label={`Source document ${docId}`}
        className="h-full w-full max-w-2xl overflow-y-auto border-l border-border bg-surface p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-start justify-between gap-4">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-wide text-accent">IBM technote · <span className="font-mono normal-case">{docId}</span></p>
            <h2 className="text-lg font-semibold">{doc ? readableTitle(doc.title) : "Loading…"}</h2>
          </div>
          <button onClick={onClose} className="rounded-lg border border-border px-2.5 py-1 text-sm text-muted hover:text-foreground" aria-label="Close">
            Close ✕
          </button>
        </div>
        {error && <ErrorBox message={error} />}
        {!doc && !error && <Spinner label="Loading document" />}
        {doc && <pre className="readable whitespace-pre-wrap font-sans text-[15px]">{doc.text}</pre>}
      </aside>
    </div>
  );
}
