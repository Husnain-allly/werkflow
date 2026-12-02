"use client";

import { useEffect, useState } from "react";
import { Card, ErrorBox, PageHeader, Spinner, Stat } from "@/components/ui";
import { api, type EvalSummary, type GateMetrics } from "@/lib/api";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export default function EvaluationPage() {
  const [data, setData] = useState<EvalSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.evaluation().then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <ErrorBox message={error} />;
  if (!data) return <Spinner label="Loading results" />;
  const best = Math.max(...data.retrieval.map((r) => r["recall@5"]));

  return (
    <div className="space-y-8">
      <PageHeader eyebrow="Evaluation" title="Measured, not assumed.">
        NVIDIA TechQA-RAG-Eval, held-out DEV split. Every setting was chosen on TRAIN; these numbers were never used
        for tuning.
      </PageHeader>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat value={pct(best)} label="Right doc in top 5" hint="Hybrid retrieval, 160 questions" tone="accent" />
        {data.gate && (
          <>
            <Stat
              value={pct(data.gate.dev_gate_plus_llm.precision)}
              label="Answers citing the right doc"
              hint={`up from ${pct(data.gate.dev_llm_only.precision)} without the gate`}
              tone="good"
            />
            <Stat
              value={pct(data.gate.dev_gate_plus_llm.abstain_rate_unanswerable)}
              label="Abstains when there is no answer"
              hint={`up from ${pct(data.gate.dev_llm_only.abstain_rate_unanswerable)}`}
              tone="good"
            />
            <Stat
              value={`${Math.round((data.gate.llm_calls_skipped / 310) * 100)}%`}
              label="LLM calls skipped"
              hint={`${data.gate.llm_calls_skipped} of 310 questions`}
            />
          </>
        )}
      </div>

      <Card>
        <h2 className="text-lg font-semibold tracking-tight">1. Retrieval: is the right document found?</h2>
        <p className="mb-4 text-sm text-muted">160 answerable questions, 28,481 documents.</p>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="sr-only">Retrieval results</caption>
            <thead>
              <tr className="border-b border-border text-left text-xs uppercase tracking-wide text-muted">
                <th className="py-2 pr-4 pl-2 font-medium">Retriever</th>
                <th className="py-2 pr-4 font-medium">Recall@5</th>
                <th className="py-2 pr-4 font-medium text-right">Recall@1</th>
                <th className="py-2 pr-4 font-medium text-right">Recall@10</th>
                <th className="py-2 pr-4 font-medium text-right">MRR@10</th>
                <th className="py-2 font-medium text-right">p95 latency</th>
              </tr>
            </thead>
            <tbody>
              {data.retrieval.map((r) => (
                <tr key={r.retriever} className={`border-b border-border last:border-0 ${r["recall@5"] === best ? "bg-accent-soft/50" : ""}`}>
                  <td className={`py-2.5 pr-4 pl-2 ${r["recall@5"] === best ? "font-semibold" : ""}`}>{r.retriever}</td>
                  <td className="py-2.5 pr-4">
                    <div className="flex items-center gap-3">
                      <div className="h-2 w-32 rounded-full bg-background" aria-hidden>
                        <div className="h-2 rounded-full bg-accent" style={{ width: `${r["recall@5"] * 100}%` }} />
                      </div>
                      <span className="font-mono tabular-nums">{pct(r["recall@5"])}</span>
                    </div>
                  </td>
                  <td className="py-2.5 pr-4 text-right font-mono tabular-nums">{pct(r["recall@1"])}</td>
                  <td className="py-2.5 pr-4 text-right font-mono tabular-nums">{pct(r["recall@10"])}</td>
                  <td className="py-2.5 pr-4 text-right font-mono tabular-nums">{r["mrr@10"].toFixed(3)}</td>
                  <td className="py-2.5 text-right font-mono tabular-nums">
                    {r.latency_ms_p95 >= 1000 ? `${(r.latency_ms_p95 / 1000).toFixed(1)} s` : `${r.latency_ms_p95.toFixed(0)} ms`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {data.gate && (
        <Card>
          <h2 className="text-lg font-semibold tracking-tight">2. Answers: saying &ldquo;I don&rsquo;t know&rdquo; before calling the LLM</h2>
          <p className="mb-4 text-sm text-muted">
            310 questions (150 have no answer in the documents). Local model qwen3:4b-instruct.
          </p>
          <GateTable before={data.gate.dev_llm_only} after={data.gate.dev_gate_plus_llm} skipped={data.gate.llm_calls_skipped} />
          <p className="mt-4 text-sm text-muted">
            Trade-off: fewer wrong answers and about half the LLM calls, but fewer questions answered. For support,
            &ldquo;not found, check the manual&rdquo; is cheaper than a confident wrong answer.
          </p>
        </Card>
      )}
    </div>
  );
}

function GateTable({ before, after, skipped }: { before: GateMetrics; after: GateMetrics; skipped: number }) {
  const rows: [string, string, string, boolean][] = [
    ["Answers citing the correct document", pct(before.precision), pct(after.precision), after.precision > before.precision],
    ["Abstains on unanswerable questions", pct(before.abstain_rate_unanswerable), pct(after.abstain_rate_unanswerable), true],
    ["Answers on answerable questions", pct(before.answer_rate_answerable), pct(after.answer_rate_answerable), false],
    ["Answer / abstain decision accuracy", pct(before.decision_accuracy), pct(after.decision_accuracy), after.decision_accuracy > before.decision_accuracy],
    ["LLM calls skipped", "0", `${skipped} of 310`, true],
  ];
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <caption className="sr-only">Confidence gate before and after</caption>
        <thead>
          <tr className="border-b border-border text-left text-xs uppercase tracking-wide text-muted">
            <th className="py-2 pr-4 font-medium">Metric</th>
            <th className="py-2 pr-4 text-right font-medium">LLM only</th>
            <th className="py-2 text-right font-medium">Gate + LLM</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, b, a, better]) => (
            <tr key={label} className="border-b border-border last:border-0">
              <td className="py-2.5 pr-4">{label}</td>
              <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-muted">{b}</td>
              <td className={`py-2.5 text-right font-mono tabular-nums ${better ? "font-semibold" : ""}`}>
                {a} <span className="sr-only">{better ? "(better)" : "(worse)"}</span>
                <span aria-hidden className={better ? "text-good" : "text-warn"}>
                  {better ? " ▲" : " ▼"}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
