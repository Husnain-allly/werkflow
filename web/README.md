# WerkFlow web app

Next.js 16 + TypeScript + Tailwind frontend for the WerkFlow API.

```bash
npm install
npm run dev          # http://localhost:3000, expects the API on http://localhost:8000
```

Set `NEXT_PUBLIC_API_URL` to point at another backend. Screens: Ask (cited answers and a
source viewer), Support inbox (draft, edit, approve or reject, with audit trail), and
Evaluation (benchmark results read from `results/`).
