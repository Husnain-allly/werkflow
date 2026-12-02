"use client";

import { useEffect, useState } from "react";
import { modelLabel, serverInfo, type ServerInfo } from "@/lib/api";

export function useServerInfo() {
  const [info, setInfo] = useState<ServerInfo | null>(null);
  useEffect(() => {
    let live = true;
    serverInfo().then((i) => live && setInfo(i));
    return () => {
      live = false;
    };
  }, []);
  return info;
}

/** Nav pill: where the model runs. */
export function RuntimePill() {
  const info = useServerInfo();
  const text =
    info?.llm_provider === "groq"
      ? `Live demo · ${modelLabel(info.llm_model)} via Groq`
      : "Runs locally · €0 per query";
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-border px-2.5 py-1 text-xs text-muted">
      <span className="h-1.5 w-1.5 rounded-full bg-good" aria-hidden />
      {text}
    </span>
  );
}

/** Honest note on the hosted demo: which model answers, and where the published numbers come from. */
export function DemoBanner() {
  const info = useServerInfo();
  if (!info?.demo) return null;
  return (
    <div className="border-b border-border bg-accent-soft">
      <p className="mx-auto max-w-6xl px-5 py-2 text-sm text-foreground/80">
        <span className="font-semibold text-accent">Live demo.</span> Answers come from{" "}
        {modelLabel(info.llm_model)}
        {info.llm_provider === "groq" ? " via Groq" : ""}. The evaluation numbers were measured with Qwen3 4B running
        locally. Inbox decisions are kept in memory and reset when the server restarts. Questions are rate-limited.
      </p>
    </div>
  );
}
