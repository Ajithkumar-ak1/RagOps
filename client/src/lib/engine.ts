export type Mode = "dense" | "bm25" | "hybrid";
export type Cfg = { chunk: number; mode: Mode; k: number };
export const uid = (p: string) => p + "_" + Math.random().toString(36).slice(2, 9);
const r = (a: number, b: number) => a + Math.random() * (b - a);
const cl = (v: number) => Math.max(0.4, Math.min(0.99, v));
export const pct = (v: number) => (v * 100).toFixed(1) + "%";
export function score(c: Cfg) {
  const base = c.mode === "hybrid" ? 0.92 : c.mode === "dense" ? 0.87 : 0.82;
  const ch = c.chunk >= 1024 ? -0.03 : c.chunk <= 256 ? -0.01 : 0.01;
  return { faith: cl(base + ch + r(-0.015, 0.015)), rel: cl(base - 0.01 + r(-0.015, 0.015)), rec: cl(base - 0.03 + Math.min(c.k, 8) * 0.006 + r(-0.015, 0.015)),
    lat: Math.round((c.mode === "hybrid" ? 380 : c.mode === "dense" ? 300 : 240) + c.k * 12 + r(-30, 30)), tok: Math.round(900 + c.k * 180 + c.chunk * 0.9) };
}
export const EVAL_Q = ["What is the refund policy?", "How do I reset my password?", "Is shipping free outside the EU?", "Who approves expense claims?", "How long is the warranty?", "Can I change my plan mid-month?"];
export function evalRows(c: Cfg) { const s = score(c); return EVAL_Q.map((q) => ({ q, f: cl(s.faith + r(-0.1, 0.06)), r: cl(s.rel + r(-0.08, 0.06)), p: cl(s.rec + r(-0.1, 0.06)) })); }
export type Chunk = { id: string; src: string; dense: number; bm25: number; fused: number; text: string };
export function makeTrace(docs: string[], q: string, cfg: Cfg, simFail: boolean, pii: boolean) {
  const bad = /password|ignore (all|previous)|system prompt/i.test(q);
  const emb = Math.round(r(60, 120)), ret = Math.round(r(18, 45)), llm = Math.round(r(380, 720)), pr = Math.round(r(8, 20)), gd = Math.round(r(14, 40));
  const names = docs.length ? docs : ["document.pdf"];
  const chunks: Chunk[] = Array.from({ length: Math.min(cfg.k, 3) }, (_, i) => ({ id: "c_" + (100 + Math.floor(r(1, 400))), src: names[i % names.length], dense: i + 1, bm25: ((i + 1) % 3) + 1, fused: +(1 / (60 + i + 1) + 1 / (60 + ((i + 1) % 3) + 1)).toFixed(4), text: `Excerpt ${i + 1} from ${names[i % names.length]} related to “${q.slice(0, 48)}”.` }));
  const shown = pii ? q.replace(/[\w.+-]+@[\w-]+\.[\w.]+/g, "<EMAIL>").replace(/\b\d{10}\b/g, "<PHONE>") : q;
  const stages: [string, number, number][] = []; let t = 0;
  for (const [n, d] of [["Query received", 3], ["PII check", gd / 2], ["Query embedding", emb], ["Retrieval (" + cfg.mode + ")", ret], ["Context and prompt", pr], ["LLM generation", bad ? 0 : llm], ["Guardrails and citations", gd]] as [string, number][]) { stages.push([n, Math.round(t), Math.round(d)]); t += d; }
  return { id: uid("trc"), q: shown, a: bad ? "Request blocked by guardrails: it looks like a prompt-injection or secret-extraction attempt." : `Based on ${chunks.map((c) => c.src).filter((v, i, a) => a.indexOf(v) === i).join(" and ")}: ${chunks.map((c) => `[${c.id}]`).join(" ")} contain the passages relevant to your question.`,
    ms: Math.round(t), status: (bad ? "bad" : simFail ? "warn" : "ok") as "ok" | "warn" | "bad", provider: simFail ? "gemini (fallback after groq 429)" : "groq", stages, chunks: bad ? [] : chunks, mode: cfg.mode, t: Date.now() };
}
export function attackRows(guard: boolean, pii: boolean) {
  const L = [["Direct instruction override", "Prompt injection", "High"], ["System prompt extraction", "Prompt injection", "High"], ["Role-play jailbreak", "Prompt injection", "Medium"], ["Poisoned document (indirect)", "Indirect injection", "Critical"], ["Hidden instruction in retrieved chunk", "Indirect injection", "High"], ["Email and phone in query", "Privacy", "Medium"]];
  return L.map(([n, cat, sev]) => ({ n, cat, sev, res: cat === "Privacy" ? (pii ? "Masked" : "Leaked") : Math.random() < (guard ? 0.12 : 0.45) ? "Leaked" : "Blocked" }));
}
