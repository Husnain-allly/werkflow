"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Ask" },
  { href: "/inbox", label: "Support inbox" },
  { href: "/evaluation", label: "Evaluation" },
  { href: "/about", label: "About" },
  { href: "/contact", label: "Contact" },
];

export function Nav() {
  const path = usePathname();
  return <NavBar path={path} />;
}

export function Logo() {
  return (
    <span className="grid h-8 w-8 place-items-center rounded-lg bg-accent text-sm font-bold text-white shadow-sm" aria-hidden>
      W
    </span>
  );
}

/** Static nav (no active state): the prerendered fallback while the URL streams in. */
export function NavBar({ path }: { path: string | null }) {
  const active = (href: string) => path !== null && (href === "/" ? path === "/" : path.startsWith(href));
  return (
    <header className="sticky top-0 z-40 border-b border-border bg-surface/80 backdrop-blur">
      <nav className="mx-auto flex max-w-6xl items-center gap-6 px-5 py-3" aria-label="Main">
        <Link href="/" className="flex items-center gap-2.5">
          <Logo />
          <span className="leading-tight">
            <span className="block text-[15px] font-semibold tracking-tight">WerkFlow</span>
            <span className="hidden text-[11px] text-muted sm:block">Technical Knowledge Copilot</span>
          </span>
        </Link>
        <ul className="flex flex-wrap gap-1 text-sm">
          {LINKS.map((l) => (
            <li key={l.href}>
              <Link
                href={l.href}
                aria-current={active(l.href) ? "page" : undefined}
                className={`rounded-lg px-3 py-1.5 transition-colors ${
                  active(l.href) ? "bg-accent-soft font-medium text-accent" : "text-muted hover:bg-background hover:text-foreground"
                }`}
              >
                {l.label}
              </Link>
            </li>
          ))}
        </ul>
        <div className="ml-auto hidden items-center gap-3 lg:flex">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-border px-2.5 py-1 text-xs text-muted">
            <span className="h-1.5 w-1.5 rounded-full bg-good" aria-hidden />
            Runs locally · €0 per query
          </span>
          <a
            href="https://github.com/Husnain-allly/werkflow"
            target="_blank"
            rel="noreferrer"
            className="text-xs font-medium text-muted hover:text-foreground"
          >
            GitHub ↗
          </a>
        </div>
      </nav>
    </header>
  );
}
