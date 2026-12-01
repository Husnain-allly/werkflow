"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Ask" },
  { href: "/inbox", label: "Support inbox" },
  { href: "/evaluation", label: "Evaluation" },
];

export function Nav() {
  const path = usePathname();
  return <NavBar path={path} />;
}

/** Static nav (no active state): the prerendered fallback while the URL streams in. */
export function NavBar({ path }: { path: string | null }) {
  const active = (href: string) => path !== null && (href === "/" ? path === "/" : path.startsWith(href));
  return (
    <header className="border-b border-border bg-surface">
      <nav className="mx-auto flex max-w-6xl items-center gap-8 px-5 py-3" aria-label="Main">
        <Link href="/" className="flex items-baseline gap-2">
          <span className="text-lg font-semibold tracking-tight">WerkFlow</span>
          <span className="hidden text-xs text-muted sm:inline">Technical Knowledge Copilot</span>
        </Link>
        <ul className="flex gap-1 text-sm">
          {LINKS.map((l) => (
            <li key={l.href}>
              <Link
                href={l.href}
                aria-current={active(l.href) ? "page" : undefined}
                className={`rounded-md px-3 py-1.5 transition-colors ${
                  active(l.href) ? "bg-accent-soft font-medium text-accent" : "text-muted hover:text-foreground"
                }`}
              >
                {l.label}
              </Link>
            </li>
          ))}
        </ul>
      </nav>
    </header>
  );
}
