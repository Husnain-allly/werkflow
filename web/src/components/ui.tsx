"use client";

import type { ReactNode } from "react";

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <section className={`rounded-2xl border border-border bg-surface p-5 shadow-[0_1px_2px_rgba(16,24,40,0.04)] ${className}`}>
      {children}
    </section>
  );
}

export function CardTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-3 flex items-center justify-between gap-3">
      <h2 className="text-xs font-semibold uppercase tracking-[0.08em] text-muted">{children}</h2>
      {aside}
    </div>
  );
}

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: ReactNode; children?: ReactNode }) {
  return (
    <div className="relative">
      <div className="hero-grid pointer-events-none absolute -inset-x-5 -top-8 h-48" aria-hidden />
      <div className="relative">
        <p className="text-xs font-semibold uppercase tracking-[0.12em] text-accent">{eyebrow}</p>
        <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">{title}</h1>
        {children && <div className="mt-3 max-w-3xl text-[15px] leading-relaxed text-muted">{children}</div>}
      </div>
    </div>
  );
}

export function Button({
  children,
  variant = "primary",
  className = "",
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "danger" }) {
  const styles = {
    primary: "bg-accent text-white shadow-sm hover:brightness-110",
    secondary: "border border-border bg-surface hover:bg-background",
    danger: "border border-bad/40 text-bad hover:bg-bad-soft",
  }[variant];
  return (
    <button
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-50 ${styles} ${className}`}
      {...props}
    >
      {children}
    </button>
  );
}

const STATUS: Record<string, { label: string; cls: string; dot: string }> = {
  new: { label: "New", cls: "bg-background text-muted border border-border", dot: "bg-muted" },
  pending: { label: "Awaiting review", cls: "bg-warn-soft text-warn", dot: "bg-warn" },
  approved: { label: "Approved", cls: "bg-good-soft text-good", dot: "bg-good" },
  rejected: { label: "Rejected", cls: "bg-bad-soft text-bad", dot: "bg-bad" },
};

export function StatusBadge({ status }: { status: string }) {
  const s = STATUS[status] ?? STATUS.new;
  return (
    <span className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-0.5 text-xs font-medium ${s.cls}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${s.dot}`} aria-hidden />
      {s.label}
    </span>
  );
}

export function Stat({ value, label, hint, tone = "default" }: { value: string; label: string; hint?: string; tone?: "default" | "accent" | "good" }) {
  const color = { default: "text-foreground", accent: "text-accent", good: "text-good" }[tone];
  return (
    <div className="rounded-2xl border border-border bg-surface p-4 shadow-[0_1px_2px_rgba(16,24,40,0.04)]">
      <p className={`text-3xl font-semibold tabular-nums tracking-tight ${color}`}>{value}</p>
      <p className="mt-1 text-sm font-medium">{label}</p>
      {hint && <p className="mt-0.5 text-xs text-muted">{hint}</p>}
    </div>
  );
}

export function ErrorBox({ message }: { message: string }) {
  return (
    <div role="alert" className="rounded-xl border border-bad/30 bg-bad-soft px-4 py-3 text-sm text-bad">
      {message}
    </div>
  );
}

export function Spinner({ label }: { label: string }) {
  return (
    <span role="status" className="inline-flex items-center gap-2 text-sm text-muted">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-border border-t-accent" aria-hidden />
      {label}
    </span>
  );
}
