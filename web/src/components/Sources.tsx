"use client";

import { useEffect, useState } from "react";
import { api, type DocumentOut, type Source } from "@/lib/api";
import { ErrorBox, Spinner } from "./ui";

export function SourceList({ sources }: { sources: Source[] }) {
  const [open, setOpen] = useState<string | null>(null);
  if (!sources.length) return null;
  // One row per document (a document can contribute several passages).
  const docs = sources.filter((s, i) => sources.findIndex((x) => x.doc_id === s.doc_id) === i);
  return (
    <>
      <ul className="divide-y divide-border">
        {docs.map((s) => (
          <li key={s.doc_id}>
            <button
              onClick={() => setOpen(s.doc_id)}
              className="flex w-full items-start gap-3 py-3 text-left hover:bg-background"
            >
              <span className="mt-0.5 font-mono text-xs text-muted">[{sources.filter((x) => x.doc_id === s.doc_id).map((x) => x.number).join(",")}]</span>
              <span className="flex-1">
                <span className="block text-sm font-medium">{s.title}</span>
                <span className="font-mono text-xs text-muted">{s.doc_id}</span>
              </span>
              {s.cited && (
                <span className="rounded-full bg-accent-soft px-2 py-0.5 text-xs font-medium text-accent">cited</span>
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
    <div className="fixed inset-0 z-50 flex justify-end bg-black/30" onClick={onClose}>
      <aside
        role="dialog"
        aria-modal="true"
        aria-label={`Source document ${docId}`}
        className="h-full w-full max-w-2xl overflow-y-auto bg-surface p-6 shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-start justify-between gap-4">
          <div>
            <p className="font-mono text-xs text-muted">{docId}</p>
            <h2 className="text-lg font-semibold">{doc?.title ?? "Loading…"}</h2>
          </div>
          <button onClick={onClose} className="rounded-md px-2 py-1 text-sm text-muted hover:text-foreground" aria-label="Close">
            Close ✕
          </button>
        </div>
        {error && <ErrorBox message={error} />}
        {!doc && !error && <Spinner label="Loading document" />}
        {doc && <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed">{doc.text}</pre>}
      </aside>
    </div>
  );
}
