import Link from "next/link";
import { Avatar } from "@/components/Avatar";
import { Card, CardTitle, PageHeader } from "@/components/ui";
import { PROFILE } from "@/lib/profile";

export const metadata = { title: "About · WerkFlow" };

const STEPS = [
  ["Find the right documents", "Keyword search (BM25) and meaning search (vectors in pgvector) run in parallel; their rankings are fused. The keyword tokenizer keeps versions and error codes like 4.1.1.1 or SQL0805N intact."],
  ["Decide if the evidence is good enough", "A small classifier looks at 7 signals from the search, for example whether both searches agree. If confidence is low, WerkFlow answers “not found” and never calls the LLM."],
  ["Answer only from the sources", "An open LLM gets the top 3 documents as numbered sources: Qwen3 4B on a laptop via Ollama (where the evaluation was run), Qwen3.8 27B via Groq in the live demo. It must cite them, or say the documents don't cover the question."],
  ["A person decides", "In the support inbox, the answer becomes a reply draft. A reviewer edits it and approves or rejects it. Every decision is stored in an audit log."],
];

const RESULTS = [
  ["71%", "of questions have the right document in the top 5 (hybrid search; 66% for either search alone)"],
  ["84%", "of unanswerable questions get an honest “not found” (59% without the confidence gate)"],
  ["53%", "of given answers cite the correct document (43% without the gate), +10 points with a 95% CI of +4 to +17"],
  ["54%", "fewer LLM calls, because weak questions stop before the model"],
];

const STACK: [string, string[]][] = [
  ["AI / ML", ["Python", "PyTorch (Apple MPS)", "sentence-transformers", "bge-small embeddings", "bm25s", "scikit-learn", "Ollama · Qwen3 4B", "Groq · Qwen3.8 27B"]],
  ["Data", ["PostgreSQL", "pgvector (HNSW)", "NVIDIA TechQA-RAG-Eval"]],
  ["Backend", ["FastAPI", "Pydantic", "MCP server"]],
  ["Frontend", ["TypeScript", "Next.js 16", "React 19", "Tailwind CSS 4"]],
  ["Cloud", ["AWS Lambda (container, arm64)", "Amazon ECR", "AWS Amplify", "IAM"]],
  ["Engineering", ["Docker", "GitHub Actions CI", "pytest"]],
];

const LESSONS = [
  ["Rerankers made it worse", "Two off-the-shelf cross-encoders were slower (1–13 s) and moved the right document down as often as up. Rejected, with the numbers."],
  ["An exact-match rule failed", "Requiring the user's exact version in the document lost more correct answers than it saved: the right document names the user's version only 41% of the time."],
  ["Tune on TRAIN, report on DEV", "Every threshold and prompt was chosen on the training split. The numbers shown here come from questions never used for tuning."],
];

export default function AboutPage() {
  return (
    <div className="space-y-10">
      <PageHeader eyebrow="About the project" title="A support copilot that knows when it doesn't know.">
        <p>
          Support teams lose time searching long technical documentation, and a confident wrong answer is worse
          than no answer. WerkFlow finds the right document, answers only with sources, abstains when the evidence
          is weak, and lets a person approve every reply.
        </p>
        <p>
          It runs on a public benchmark: 28,481 IBM support documents and 910 real customer questions, 300 of
          which have no answer in the documents. That makes every claim measurable.
        </p>
      </PageHeader>

      <section>
        <h2 className="mb-4 text-xl font-semibold tracking-tight">How it works</h2>
        <ol className="grid gap-4 md:grid-cols-2">
          {STEPS.map(([title, body], i) => (
            <li key={title}>
              <Card className="h-full">
                <div className="flex items-start gap-3">
                  <span className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-accent-soft text-sm font-semibold text-accent">
                    {i + 1}
                  </span>
                  <div>
                    <h3 className="font-semibold">{title}</h3>
                    <p className="mt-1.5 leading-relaxed text-muted">{body}</p>
                  </div>
                </div>
              </Card>
            </li>
          ))}
        </ol>
      </section>

      <section>
        <h2 className="mb-4 text-xl font-semibold tracking-tight">Results on held-out questions</h2>
        <div className="grid gap-4 sm:grid-cols-2">
          {RESULTS.map(([v, t]) => (
            <div key={v} className="flex items-start gap-4 rounded-2xl border border-border bg-surface p-5">
              <span className="text-3xl font-semibold tabular-nums tracking-tight text-accent">{v}</span>
              <p className="leading-relaxed text-muted">{t}</p>
            </div>
          ))}
        </div>
        <p className="mt-3 text-sm text-muted">
          Full tables on the <Link href="/evaluation" className="text-accent underline-offset-4 hover:underline">evaluation page</Link>.
        </p>
      </section>

      <section>
        <h2 className="mb-4 text-xl font-semibold tracking-tight">What didn&rsquo;t work (and why that matters)</h2>
        <div className="grid gap-4 md:grid-cols-3">
          {LESSONS.map(([title, body]) => (
            <Card key={title}>
              <h3 className="font-semibold">{title}</h3>
              <p className="mt-1.5 leading-relaxed text-muted">{body}</p>
            </Card>
          ))}
        </div>
        <p className="mt-3 text-sm text-muted">
          All 17 design decisions are written up in{" "}
          <a href={`${PROFILE.repo}/blob/main/docs/decisions.md`} target="_blank" rel="noreferrer" className="text-accent underline-offset-4 hover:underline">
            docs/decisions.md
          </a>
          .
        </p>
      </section>

      <section>
        <h2 className="mb-4 text-xl font-semibold tracking-tight">Tech stack</h2>
        <Card>
          <dl className="space-y-4">
            {STACK.map(([group, items]) => (
              <div key={group} className="grid gap-2 sm:grid-cols-[9rem_1fr] sm:items-center">
                <dt className="text-sm font-semibold text-muted">{group}</dt>
                <dd className="flex flex-wrap gap-2">
                  {items.map((it) => (
                    <span key={it} className="rounded-lg border border-border bg-background px-2.5 py-1 text-sm">
                      {it}
                    </span>
                  ))}
                </dd>
              </div>
            ))}
          </dl>
        </Card>
      </section>

      <Card>
        <CardTitle>Built by</CardTitle>
        <div className="flex flex-wrap items-center gap-5">
          <Avatar size={104} />
          <div className="flex-1">
            <p className="text-lg font-semibold">{PROFILE.name}</p>
            <p className="text-muted">
              {PROFILE.role} · {PROFILE.study}
            </p>
          </div>
          <Link href="/contact" className="rounded-lg bg-accent px-4 py-2 text-sm font-medium text-white hover:brightness-110">
            Get in touch
          </Link>
        </div>
      </Card>
    </div>
  );
}
