# RAGOps UI (v2)
Next.js 14, TypeScript, Geist and Instrument Serif (self-hosted through npm, no Google Fonts fetch) and custom SVG charts.

```
npm install
npm run dev        # development
npm run preview    # production build + start: fastest page loads
```

Open http://localhost:3000 for the landing page. Any email and a password of 10+ characters works.

Everything is a working front-end demo: projects, uploads, playground, traces, experiments, sweeps, evaluations, baselines, security runs and settings are simulated in the browser (`src/lib/engine.ts`) and saved to localStorage (`src/lib/store.tsx`).

To connect the real backend, replace the actions in `store.tsx` with API calls (access token in memory, refresh cookie with CSRF header).
