"use client";

import { useState } from "react";
import { SourceList } from "@/components/Sources";
import { Button, Card, ErrorBox, Spinner } from "@/components/ui";
import { api, type AskResponse } from "@/lib/api";

const EXAMPLES = [
  "Streams jobs don't pick up environment variables from .bashrc after upgrading to 4.1.1.1",
  "How do I fix error 1152 when installing an IBM product on Windows?",
  "How do I bake a chocolate cake?",
];

export default function AskPage() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<AskResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(q: string) {
    if (q.trim().length < 3) return;
    setQuestion(q);
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await api.ask(q));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Ask the documentation</h1>
        <p className="mt-1 text-sm text-muted">
          Answers come only from 28,481 IBM support technotes, with sources. If the evidence is weak, WerkFlow says so.
        </p>
      </div>

      <Card>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submit(question);
          }}
          className="space-y-3"
        >
          <label htmlFor="q" className="sr-only">Question</label>
          <textarea
            id="q"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit(question);
            }}
            rows={3}
            placeholder="Describe the problem, e.g. product, version and error message"
            className="w-full resize-y rounded-lg border border-border bg-background p-3 text-sm outline-none focus:border-accent"
          />
          <div className="flex flex-wrap items-center gap-3">
            <Button type="submit" disabled={loading || question.trim().length < 3}>
              {loading ? "Searching…" : "Ask"}
            </Button>
            <span className="text-xs text-muted">⌘ + Enter</span>
          </div>
        </form>
        <div className="mt-4 flex flex-wrap gap-2">
          {EXAMPLES.map((ex) => (
            <button
              key={ex}
              onClick={() => submit(ex)}
              disabled={loading}
              className="rounded-full border border-border px-3 py-1 text-xs text-muted hover:border-accent hover:text-accent disabled:opacity-50"
            >
              {ex}
            </button>
          ))}
        </div>
      </Card>

      {loading && <Spinner label="Searching documents and checking evidence (about 20 s on a laptop GPU)" />}
      {error && <ErrorBox message={error} />}
      {result && <AnswerView result={result} />}
    </div>
  );
}

function AnswerView({ result }: { result: AskResponse }) {
  return (
    <div className="grid gap-6 lg:grid-cols-5">
      <Card className="lg:col-span-3">
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-muted">Answer</h2>
        {result.answerable ? (
          <p className="whitespace-pre-wrap leading-relaxed">{result.answer}</p>
        ) : (
          <div className="rounded-lg bg-background p-4">
            <p className="font-medium">Not found in the documentation.</p>
            <p className="mt-1 text-sm text-muted">
              {result.gated
                ? "Search confidence was too low, so the AI was not asked. This avoids a confident wrong answer."
                : "The retrieved documents don't address this specific problem."}
            </p>
          </div>
        )}
        <dl className="mt-5 flex flex-wrap gap-x-6 gap-y-1 text-xs text-muted">
          {result.confidence !== null && (
            <div>
              <dt className="inline">Search confidence: </dt>
              <dd className="inline font-mono">{result.confidence.toFixed(2)}</dd>
            </div>
          )}
          <div>
            <dt className="inline">Time: </dt>
            <dd className="inline font-mono">{result.total_seconds.toFixed(1)} s</dd>
          </div>
        </dl>
        {result.check && (
          <details className="mt-4 text-sm">
            <summary className="cursor-pointer text-muted">How the model checked the sources</summary>
            <p className="mt-2 whitespace-pre-wrap text-muted">{result.check}</p>
          </details>
        )}
      </Card>
      <Card className="lg:col-span-2">
        <h2 className="mb-1 text-sm font-semibold uppercase tracking-wide text-muted">Sources</h2>
        {result.sources.length ? (
          <>
            <p className="mb-2 text-xs text-muted">Click a source to read the original document.</p>
            <SourceList sources={result.sources} />
          </>
        ) : (
          <p className="text-sm text-muted">No sources were sent to the AI.</p>
        )}
      </Card>
    </div>
  );
}
