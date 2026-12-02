import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Suspense } from "react";
import { Nav, NavBar } from "@/components/Nav";
import { DemoBanner } from "@/components/ServerInfo";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "WerkFlow: Technical Knowledge Copilot",
  description: "Evaluated, citation-grounded answers and human-approved replies for technical support.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full flex flex-col">
        <Suspense fallback={<NavBar path={null} />}>
          <Nav />
        </Suspense>
        <DemoBanner />
        <main className="mx-auto w-full max-w-6xl flex-1 px-5 py-10">{children}</main>
        <footer className="border-t border-border">
          <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2 px-5 py-5 text-xs text-muted">
            <span>Demo on the public TechQA benchmark (IBM technotes, Apache-2.0).</span>
            <span>AI drafts are never sent without human approval.</span>
          </div>
        </footer>
      </body>
    </html>
  );
}
