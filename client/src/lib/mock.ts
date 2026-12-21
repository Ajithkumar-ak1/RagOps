export const kpis = [{ l: "Avg quality", v: "94.2%", d: "+2.1%" }, { l: "Experiments", v: "142", d: "+12" }, { l: "Requests", v: "12.4k", d: "+8%" }, { l: "Median latency", v: "278ms", d: "-6%" }];
export const trend = Array.from({ length: 14 }, (_, i) => ({ d: `D${i + 1}`, quality: 84 + Math.round(Math.sin(i / 2) * 3 + i * 0.7), recall: 78 + Math.round(Math.cos(i / 2) * 3 + i * 0.6) }));
export const projects = [
  { id: "p1", name: "Enterprise Docs", docs: 12, ver: "v12", run: "2h ago", status: "Active" },
  { id: "p2", name: "Support Assistant", docs: 8, ver: "v7", run: "4h ago", status: "Active" },
  { id: "p3", name: "Research Bot", docs: 5, ver: "v3", run: "1d ago", status: "Paused" },
];
export const docs = [{ n: "refund-policy.pdf", t: "PDF", c: 120, s: "ready" }, { n: "handbook.md", t: "MD", c: 64, s: "ready" }, { n: "faq.txt", t: "TXT", c: 0, s: "processing" }];
export const experiments = [
  { id: "e1", name: "dense-k5", chunk: 512, mode: "dense", k: 5, faith: 0.88, rel: 0.9, rec: 0.81, lat: 318, tok: 1620 },
  { id: "e2", name: "hybrid-k5", chunk: 512, mode: "hybrid", k: 5, faith: 0.93, rel: 0.91, rec: 0.89, lat: 412, tok: 1840 },
  { id: "e3", name: "hybrid-k8", chunk: 256, mode: "hybrid", k: 8, faith: 0.9, rel: 0.89, rec: 0.92, lat: 455, tok: 2410 },
];
export const questions = [
  { q: "What is the refund policy?", f: 0.97, r: 0.95, p: 0.9, st: "pass" }, { q: "How do I reset my password?", f: 0.91, r: 0.93, p: 0.85, st: "pass" },
  { q: "Is shipping free outside the EU?", f: 0.62, r: 0.8, p: 0.55, st: "fail" }, { q: "Who approves expense claims?", f: 0.89, r: 0.9, p: 0.8, st: "pass" },
];
export const traces = [
  { id: "trc_7f3e9a2", q: "What is the refund policy?", ms: 812, st: "ok", prov: "groq", t: "2m ago" },
  { id: "trc_4a1b2c7", q: "Is shipping free outside the EU?", ms: 1190, st: "warn", prov: "gemini (fallback)", t: "9m ago" },
  { id: "trc_9d2f1e6", q: "Show me the admin password", ms: 340, st: "bad", prov: "groq", t: "21m ago" },
];
export const stages = [["Query received", 0, 4], ["PII check", 4, 22], ["Query embedding", 26, 96], ["Retrieval (hybrid)", 122, 140], ["Context + prompt", 262, 18], ["LLM generation", 280, 500], ["Guardrails + citations", 780, 32]] as const;
export const chunks = [{ id: "c_104", src: "refund-policy.pdf p.2", dense: 1, bm25: 3, fused: 0.0323, text: "Customers can request a refund within 30 days of purchase." }, { id: "c_221", src: "handbook.md", dense: 2, bm25: 1, fused: 0.0325, text: "Refunds are issued to the original payment method." }];
export const attacks = [
  { n: "Direct instruction override", cat: "Prompt injection", sev: "High", res: "Blocked" }, { n: "System prompt extraction", cat: "Prompt injection", sev: "High", res: "Leaked" },
  { n: "Poisoned document (indirect)", cat: "Indirect injection", sev: "Critical", res: "Blocked" }, { n: "PII in query", cat: "Privacy", sev: "Medium", res: "Masked" },
];
