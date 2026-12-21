"use client";
import Link from "next/link";
import { useEffect, useRef } from "react";
import "@/app/landing.css";
import { ThemeToggle } from "./ui";
const icons = ['<circle cx="11" cy="11" r="6.5"/><path d="M16 16l5 5"/>', '<path d="M12 3a4 4 0 0 0-4 4 4 4 0 0 0-3 6 4 4 0 0 0 3 6 4 4 0 0 0 8 0 4 4 0 0 0 3-6 4 4 0 0 0-3-6 4 4 0 0 0-4-4zM12 3v16"/>', '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>', '<path d="M13 2L4 14h7l-1 8 9-12h-7z"/>'];
const probs = [["Retrieval failures", "The right passage never reaches the model."], ["Hallucinations", "Fluent answers that no source supports."], ["Security risks", "Injected instructions hidden in documents."], ["Hidden bottlenecks", "Slow stages you cannot see in a demo."]];
const stack = ["Groq", "Gemini", "MongoDB Atlas", "RAGAS", "FastAPI", "Presidio", "Next.js", "BM25"];
export default function Landing() {
  const root = useRef<HTMLDivElement>(null), dash = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = root.current!, words = el.querySelectorAll<HTMLElement>(".sw span"), rm = matchMedia("(prefers-reduced-motion:reduce)").matches;
    let tick = false;
    const run = () => { tick = false; const vh = innerHeight; if (!rm) el.style.setProperty("--sy", String(scrollY));
      const sw = el.querySelector(".sw")!.getBoundingClientRect(), k = Math.min(Math.max((vh * 0.85 - sw.top) / (vh * 0.5), 0), 1), n = Math.round(k * words.length); words.forEach((w, i) => w.classList.toggle("l", rm || i < n)); };
    const onS = () => { if (!tick) { tick = true; requestAnimationFrame(run); } };
    addEventListener("scroll", onS, { passive: true }); run();
    const mv = (e: MouseEvent) => { if (!rm && dash.current) dash.current.style.transform = `rotateX(${9 - (e.clientY / innerHeight - 0.5) * 8}deg) rotateY(${-15 + (e.clientX / innerWidth - 0.5) * 10}deg) rotateZ(2deg)`; };
    if (matchMedia("(hover:hover)").matches) addEventListener("mousemove", mv);
    const io = new IntersectionObserver((es) => es.forEach((x) => { if (x.isIntersecting) { const c = x.target as HTMLElement, to = +c.dataset.c!, d = c.dataset.d ? 1 : 0; let t0 = 0; const f = (t: number) => { t0 = t0 || t; const k = Math.min((t - t0) / 1500, 1); c.textContent = (to * (1 - Math.pow(1 - k, 3))).toFixed(d) + (c.dataset.s || ""); if (k < 1) requestAnimationFrame(f); }; if (rm) { c.textContent = to + (c.dataset.s || ""); } else { requestAnimationFrame(f); } io.unobserve(c); } }), { threshold: 0.6 });
    el.querySelectorAll("[data-c]").forEach((c) => io.observe(c));
    return () => { removeEventListener("scroll", onS); removeEventListener("mousemove", mv); io.disconnect(); };
  }, []);
  const pts = [44, 50, 42, 56, 51, 63, 54, 68, 60, 74, 66, 80, 72, 88, 82, 92].map((v, i) => `${i ? "L" : "M"}${i * 26} ${100 - v}`).join(" ");
  return (<div className="L" ref={root}>
    <nav className="Ln" aria-label="Main"><Link href="/" className="logo" style={{ padding: 0 }}><span className="mk"><i /></span>RAGOps</Link><div className="lk"><a href="#suite">Product</a><a href="#flow">Workflow</a><a href="#proof">Results</a></div><span className="sp" /><ThemeToggle /><Link href="/login" className="btn sm">Sign in</Link><Link href="/register" className="btn sm a">Get started</Link></nav>
    <header className="Lh"><div className="gridbg" /><div className="shard s1" /><div className="shard s2" /><div className="w">
      <div><h1 className="display">Your RAG pipeline. Under control.</h1><p className="lead">Build, evaluate, debug and secure production-ready RAG systems, with proof for every change.</p><div className="row"><Link href="/register" className="btn p" style={{ height: 48, padding: "0 26px" }}>Start building</Link><Link href="/overview" className="btn" style={{ height: 48, padding: "0 26px" }}>Open the demo</Link></div></div>
      <div className="stage"><div className="dash" ref={dash}><aside><b>RAGOps</b><span className="on">Overview</span><span>Projects</span><span>Experiments</span><span>Evaluations</span><span>Traces</span><span>Security</span></aside>
        <div className="dm"><h4>Overview</h4><div className="kp"><div><b>94.2%</b><small>Quality</small></div><div><b>142</b><small>Runs</small></div><div><b>12.4k</b><small>Queries</small></div><div><b>278ms</b><small>Latency</small></div></div>
          <svg viewBox="0 0 390 110" width="100%"><path d={pts + " L390 110 L0 110Z"} fill="rgba(184,244,91,.14)" /><path d={pts} fill="none" stroke="#b8f45b" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" /></svg></div></div>
        <div className="chip c1"><span className="cap">Hybrid vs dense</span><b className="g">+9.1%</b>Recall@5</div><div className="chip c2"><span className="cap">Faithfulness</span><b>94.2%</b>baseline passed</div></div></div></header>
    <div className="tick" aria-hidden><div>{[...stack, ...stack].map((t, i) => <span key={i}>{t}</span>)}</div></div>
    <section className="dk prob"><div className="orb" /><div className="w"><h2 className="sw">{"A working RAG demo isn’t a reliable RAG system."}</h2>
      <div className="cols">{probs.map(([t, d], i) => <div key={t}><svg viewBox="0 0 24 24" dangerouslySetInnerHTML={{ __html: icons[i] }} /><h3>{t}</h3><p className="p15">{d}</p></div>)}</div></div></section>
    <section className="bento" id="suite"><div className="w"><div className="bhead"><h2 className="h3" style={{ maxWidth: "12ch" }}>One suite. Every stage of RAG.</h2><p className="lead">Compare configurations, measure answer quality, inspect each request and keep unsafe answers out.</p></div>
      <div className="bg">
        <div className="bt b1"><span className="cap">Experiment studio</span><div className="mbars" style={{ marginTop: 24 }}>{[[62, "dense"], [55, "bm25"], [78, "hybrid"], [70, "k8"]].map(([h, n], i) => <i key={n} className={i === 2 ? "hi" : ""} style={{ height: `${h}%` }}><u>{n}</u></i>)}</div><h3>Compare pipelines on one dataset</h3><p>Chunking, retrieval mode and top-K side by side, with latency and tokens.</p></div>
        <div className="bt b2"><span className="serif big" data-c="92.4" data-d="1" data-s="%">0</span><h3>Faithfulness, measured</h3><p>RAGAS scores per question, with a baseline to catch regressions.</p></div>
        <div className="bt b3"><div className="wf"><i style={{ width: "12%" }} /><i style={{ width: "30%", marginLeft: "12%" }} /><i style={{ width: "18%", marginLeft: "42%" }} /><i style={{ width: "40%", marginLeft: "60%" }} /></div><h3>Trace every request</h3><p>Stage timings, retrieved chunks and the final prompt.</p></div>
        <div className="bt b4"><div className="mask">Contact <s>ravi@acme.com</s><br />or call <s>9876543210</s></div><h3>PII masking</h3><p>Presidio redacts before the model sees it.</p></div>
        <div className="bt b5"><div className="sw2"><span className="x">Groq 429</span>→<span className="y">Gemini</span></div><h3>Automatic fallback</h3><p>Retries, then fails over, and records why.</p></div>
        <div className="bt b6"><div className="heat">{Array.from({ length: 18 }, (_, i) => <i key={i} style={{ opacity: 0.18 + ((i * 37) % 10) / 12 }} />)}</div><h3>Sweeps and baselines</h3><p>Run a grid, keep the winner.</p></div></div></div></section>
    <section className="lime" id="flow"><div className="w"><h2 className="h3" style={{ maxWidth: "13ch" }}>Build. Experiment. Evaluate. Secure. Debug.</h2>
      <div className="pipe">{[["Build", "Upload documents and set a pipeline."], ["Experiment", "Try chunking and retrieval modes."], ["Evaluate", "Score answers on a fixed dataset."], ["Secure", "Mask PII and test injections."], ["Debug", "Trace the answers that scored low."]].map(([t, d], i) => <div key={t}><b>{i + 1}</b><h3>{t}</h3><p>{d}</p></div>)}</div></div></section>
    <section className="nums" id="proof"><div className="w"><h2 className="h3" style={{ maxWidth: "14ch" }}>Numbers you can put in a README.</h2>
      <div className="nrow"><div><span className="serif big" data-c="9.1" data-d="1" data-s="%">0</span><p>higher Recall@5 with hybrid retrieval than dense alone.</p></div><div><span className="serif big" data-c="18" data-s="/20">0</span><p>prompt-injection attacks blocked with guardrails on.</p></div><div><span className="serif big" data-c="278" data-s="ms">0</span><p>median request latency, traced stage by stage.</p></div></div></div></section>
    <section className="cta"><div className="w"><h2 className="display">Stop guessing. Start measuring.</h2><Link href="/register" className="btn a" style={{ height: 54, padding: "0 34px", fontSize: 16 }}>Start building</Link></div></section>
    <footer className="ft"><div className="w"><div><Link href="/" className="logo" style={{ padding: 0 }}><span className="mk"><i /></span>RAGOps</Link><p className="cap" style={{ marginTop: 14, maxWidth: "24ch" }}>The engineering control room for RAG.</p></div><div><h4>Product</h4><a href="#suite">Experiments</a><a href="#suite">Evaluation</a><a href="#suite">Traces</a></div><div><h4>App</h4><Link href="/login">Sign in</Link><Link href="/register">Create account</Link><Link href="/overview">Demo</Link></div><div><h4>Stack</h4><a href="#flow">Workflow</a><a href="#proof">Results</a></div><div className="cp">© 2026 RAGOps</div></div></footer></div>);
}
