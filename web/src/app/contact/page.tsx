import { Avatar } from "@/components/Avatar";
import { Card, PageHeader } from "@/components/ui";
import { PROFILE } from "@/lib/profile";

export const metadata = { title: "Contact · WerkFlow" };

export default function ContactPage() {
  const links = [
    PROFILE.linkedin && { label: "LinkedIn", value: "Connect or send a message", href: PROFILE.linkedin },
    { label: "GitHub", value: PROFILE.github.replace("https://", ""), href: PROFILE.github },
    { label: "Source code", value: "WerkFlow repository", href: PROFILE.repo },
    PROFILE.email && { label: "Email", value: PROFILE.email, href: `mailto:${PROFILE.email}` },
  ].filter(Boolean) as { label: string; value: string; href: string }[];

  return (
    <div className="space-y-8">
      <PageHeader eyebrow="Contact" title="Let's talk.">
        <p>Questions about WerkFlow, feedback on the evaluation, or a role where this kind of work fits? I&rsquo;d be glad to hear from you.</p>
      </PageHeader>

      <div className="grid gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-2">
          <div className="flex flex-col items-center text-center">
            <Avatar size={200} />
            <h2 className="mt-4 text-xl font-semibold">{PROFILE.name}</h2>
            <p className="text-accent">{PROFILE.role}</p>
            <p className="mt-1 text-sm text-muted">{PROFILE.study}</p>
            <p className="text-sm text-muted">{PROFILE.location}</p>
            <p className="readable mt-4 text-[15px] text-muted">{PROFILE.bio}</p>
            <span className="mt-5 inline-flex items-center gap-2 rounded-full bg-good-soft px-3 py-1 text-sm font-medium text-good">
              <span className="h-2 w-2 rounded-full bg-good" aria-hidden />
              Open to: {PROFILE.openTo}
            </span>
          </div>
        </Card>

        <div className="space-y-3 lg:col-span-3">
          {links.map((l) => (
            <a
              key={l.label}
              href={l.href}
              target={l.href.startsWith("mailto:") ? undefined : "_blank"}
              rel="noreferrer"
              className="group flex items-center justify-between gap-4 rounded-2xl border border-border bg-surface p-5 transition hover:border-accent"
            >
              <span>
                <span className="block font-semibold">{l.label}</span>
                <span className="text-muted">{l.value}</span>
              </span>
              <span className="text-muted transition group-hover:translate-x-0.5 group-hover:text-accent" aria-hidden>
                →
              </span>
            </a>
          ))}
          <Card>
            <h3 className="font-semibold">Good things to ask me about</h3>
            <ul className="mt-2 list-disc space-y-1 pl-5 leading-relaxed text-muted">
              <li>Why hybrid search beat both keyword and vector search here</li>
              <li>How the confidence gate decides to abstain, and its trade-off</li>
              <li>Why the rerankers failed on technical support data</li>
              <li>Fine-tuning embeddings on a 16 GB laptop</li>
            </ul>
          </Card>
        </div>
      </div>
    </div>
  );
}
