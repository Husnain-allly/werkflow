"use client";

import { useState } from "react";
import { ConfidenceMeter, HowItWorks, PipelineTrace } from "@/components/Pipeline";
import { SourceList } from "@/components/Sources";
import { Button, Card, CardTitle, ErrorBox, PageHeader, Spinner } from "@/components/ui";
import { api, type AskResponse } from "@/lib/api";

const EXAMPLES = [
  { tag: "Answerable", q: "Streams jobs don't pick up environment variables from .bashrc after upgrading to 4.1.1.1" },
  { tag: "Error code", q: "How do I fix error 1152 when installing an IBM product on Windows?" },
  { tag: "Out of scope", q: "How do I bake a chocolate cake?" },
];

const KPIS = [
  ["28,481", "IBM technotes indexed"],
  ["71%", "right doc in top 5 (hybrid)"],
  ["84%", "abstains when there is no answer"],
  ["€0", "local models, no API"],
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
    <div className="space-y-8">
      <PageHeader eyebrow="Ask the documentation" title="Answers with sources, or an honest “not found”.">
        Every answer comes only from IBM support technotes and cites them. When the evidence is weak, WerkFlow
        abstains instead of guessing.
      </PageHeader>

      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {KPIS.map(([v, l]) => (
          <div key={l} className="rounded-xl border border-border bg-surface px-4 py-3">
            <dt className="text-xs text-muted">{l}</dt>
            <dd className="text-xl font-semibold tabular-nums tracking-tight">{v}</dd>
          </div>
        ))}
      </dl>

      <Card className="p-0">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submit(question);
          }}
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
            placeholder="Describe the problem: product, version and the exact error message…"
            className="block w-full resize-y rounded-t-2xl bg-transparent px-5 pt-5 pb-2 text-[15px] leading-relaxed outline-none placeholder:text-muted/70"
          />
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border px-5 py-3">
            <span className="text-xs text-muted">
              <kbd className="rounded border border-border bg-background px-1.5 py-0.5 font-mono text-[10px]">⌘</kbd>{" "}
              <kbd className="rounded border border-border bg-background px-1.5 py-0.5 font-mono text-[10px]">Enter</kbd> to ask
            </span>
            <Button type="submit" disabled={loading || question.trim().length < 3}>
              {loading ? "Searching…" : "Ask WerkFlow"}
            </Button>
          </div>
        </form>
      </Card>

      <div>
        <p className="mb-2 text-xs font-medium text-muted">Try an example</p>
        <div className="grid gap-3 md:grid-cols-3">
          {EXAMPLES.map((ex) => (
            <button
              key={ex.q}
              onClick={() => submit(ex.q)}
              disabled={loading}
              className="group flex flex-col items-start rounded-xl border border-border bg-surface p-3 text-left transition hover:border-accent hover:shadow-sm disabled:opacity-50"
            >
              <span
                className={`text-[11px] font-semibold uppercase tracking-wide ${ex.tag === "Out of scope" ? "text-warn" : "text-accent"}`}
              >
                {ex.tag}
              </span>
              <span className="mt-1 block text-sm leading-snug group-hover:text-foreground">{ex.q}</span>
            </button>
          ))}
        </div>
      </div>

      {error && <ErrorBox message={error} />}
      {loading && (
        <div className="space-y-3">
          <Spinner label="Searching 28,481 documents and checking the evidence (about 20 s on a laptop GPU)" />
          <HowItWorks running />
        </div>
      )}
      {result && <AnswerView result={result} />}
      {!result && !loading && !error && (
        <section>
          <h2 className="mb-3 text-xs font-semibold uppercase tracking-[0.08em] text-muted">How it works</h2>
          <HowItWorks />
        </section>
      )}
    </div>
  );
}

function AnswerView({ result }: { result: AskResponse }) {
  return (
    <div className="space-y-6">
      <Card>
        <PipelineTrace result={result} />
      </Card>
      <div className="grid gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardTitle
            aside={<span className="font-mono text-xs text-muted">{result.total_seconds.toFixed(1)} s total</span>}
          >
            Answer
          </CardTitle>
          {result.answerable ? (
            <p className="whitespace-pre-wrap text-[15px] leading-relaxed">{result.answer}</p>
          ) : (
            <div className="rounded-xl border border-warn/30 bg-warn-soft p-4">
              <p className="font-medium text-warn">Not found in the documentation</p>
              <p className="mt-1 text-sm text-muted">
                {result.gated
                  ? "Search confidence was too low, so the LLM was never asked. This avoids a confident wrong answer."
                  : "The model read the top documents and found that none of them addresses this problem."}
              </p>
            </div>
          )}
          {result.confidence !== null && (
            <div className="mt-6 border-t border-border pt-4">
              <ConfidenceMeter value={result.confidence} threshold={result.threshold ?? 0.41} />
            </div>
          )}
          {result.check && (
            <details className="mt-4 text-sm">
              <summary className="cursor-pointer text-muted hover:text-foreground">How the model checked the sources</summary>
              <p className="mt-2 whitespace-pre-wrap rounded-lg bg-background p-3 text-muted">{result.check}</p>
            </details>
          )}
        </Card>
        <Card className="lg:col-span-2">
          <CardTitle>Sources</CardTitle>
          {result.sources.length ? (
            <>
              <p className="mb-2 text-xs text-muted">Click a source to read the original technote.</p>
              <SourceList sources={result.sources} />
            </>
          ) : (
            <p className="text-sm text-muted">No sources were sent to the LLM.</p>
          )}
        </Card>
      </div>
    </div>
  );
}
