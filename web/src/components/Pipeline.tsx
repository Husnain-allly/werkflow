"use client";

import { modelLabel, type AskResponse } from "@/lib/api";
import { useServerInfo } from "./ServerInfo";

type StepState = "done" | "skipped" | "stopped" | "running" | "idle";

const STEPS = [
  { title: "Retrieve", body: "BM25 keyword search + vector search (pgvector), fused with RRF. Top 3 technotes." },
  { title: "Confidence gate", body: "A small classifier on 7 retrieval signals. Weak evidence means abstain, no LLM call." },
  { title: "Grounded answer", body: "An open LLM (Qwen3) answers only from numbered sources, or says not found." },
  { title: "Cited result", body: "Every claim links to a source. In the inbox, a person approves before anything is sent." },
];

function Dot({ state, n }: { state: StepState; n: number }) {
  const cls: Record<StepState, string> = {
    done: "bg-accent text-white border-accent",
    stopped: "bg-warn text-white border-warn",
    skipped: "bg-surface text-muted border-dashed border-border",
    running: "bg-accent-soft text-accent border-accent animate-pulse",
    idle: "bg-surface text-muted border-border",
  };
  return (
    <span className={`grid h-7 w-7 shrink-0 place-items-center rounded-full border text-xs font-semibold ${cls[state]}`}>
      {state === "done" ? "✓" : n}
    </span>
  );
}

/** Static explainer shown before the first question. */
export function HowItWorks({ running = false }: { running?: boolean }) {
  return (
    <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      {STEPS.map((s, i) => (
        <li key={s.title} className="rounded-2xl border border-border bg-surface p-4">
          <div className="flex items-center gap-2">
            <Dot state={running ? (i === 0 ? "running" : "idle") : "idle"} n={i + 1} />
            <h3 className="text-sm font-semibold">{s.title}</h3>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-muted">{s.body}</p>
        </li>
      ))}
    </ol>
  );
}

/** What actually happened for this question. */
export function PipelineTrace({ result }: { result: AskResponse }) {
  const info = useServerInfo();
  const where = info?.llm_provider === "groq" ? "via Groq" : "local";
  const retrievalS = Math.max(0, result.total_seconds - result.llm_seconds);
  const docs = new Set(result.sources.map((s) => s.doc_id)).size;
  const steps: { title: string; detail: string; state: StepState }[] = [
    { title: "Retrieve", detail: `${docs || 3} technotes · ${retrievalS.toFixed(1)} s`, state: "done" },
    {
      title: "Confidence gate",
      detail: result.gated ? "Too weak: abstained" : result.confidence !== null ? `Passed (${result.confidence.toFixed(2)})` : "Off",
      state: result.gated ? "stopped" : "done",
    },
    {
      title: "LLM",
      detail: result.gated
        ? "Skipped: no LLM call"
        : `${result.llm_seconds.toFixed(1)} s · ${modelLabel(info?.llm_model ?? null)} ${where}`,
      state: result.gated ? "skipped" : "done",
    },
    {
      title: "Result",
      detail: result.answerable ? `Answer, ${result.sources.filter((s) => s.cited).length ? "cited" : "no citation"}` : "Not found",
      state: result.answerable ? "done" : "stopped",
    },
  ];
  return (
    <ol className="flex flex-col gap-3 sm:flex-row sm:items-center">
      {steps.map((s, i) => (
        <li key={s.title} className="flex flex-1 items-center gap-3">
          <Dot state={s.state} n={i + 1} />
          <div className="min-w-0">
            <p className={`text-sm font-medium ${s.state === "skipped" ? "text-muted line-through" : ""}`}>{s.title}</p>
            <p className="truncate text-xs text-muted">{s.detail}</p>
          </div>
          {i < steps.length - 1 && <span className="ml-auto hidden h-px flex-1 bg-border sm:block" aria-hidden />}
        </li>
      ))}
    </ol>
  );
}

/** Gate probability on a 0..1 bar with the abstain threshold marked. */
export function ConfidenceMeter({ value, threshold }: { value: number; threshold: number }) {
  const pass = value >= threshold;
  return (
    <div>
      <div className="mb-1.5 flex items-baseline justify-between text-xs">
        <span className="font-medium">Retrieval confidence</span>
        <span className={`font-mono tabular-nums ${pass ? "text-good" : "text-warn"}`}>
          {value.toFixed(2)} {pass ? "≥" : "<"} {threshold.toFixed(2)}
        </span>
      </div>
      <div
        className="relative h-2 rounded-full bg-background"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={1}
        aria-valuenow={value}
        aria-label="Retrieval confidence"
      >
        <div className={`h-2 rounded-full ${pass ? "bg-good" : "bg-warn"}`} style={{ width: `${value * 100}%` }} />
        <span className="absolute -top-1 h-4 w-0.5 rounded bg-foreground/70" style={{ left: `${threshold * 100}%` }} aria-hidden />
      </div>
      <p className="mt-1.5 text-[11px] text-muted">
        Marker = abstain threshold, chosen on the TRAIN split. Below it, WerkFlow says &ldquo;not found&rdquo; without asking the LLM.
      </p>
    </div>
  );
}
