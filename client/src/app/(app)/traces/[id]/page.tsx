"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Card, Empty, PageHead, Running } from "@/components/ui";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { useApp } from "@/lib/store";
export default function Page() {
  const { id } = useParams<{ id: string }>(), { s, proj, fetchTrace } = useApp(), t = s.traces.find((x) => x.id === id);
  const [done, setDone] = useState(false), [err, setErr] = useState<AppErrorModel | null>(null);
  const needsFetch = !t || t.stages.length === 0;
  const loading = needsFetch && !done && !err;
  useEffect(() => {
    if (!needsFetch) return;
    let cancelled = false;
    fetchTrace(id)
      .catch((ex) => {
        if (!cancelled) setErr(toAppError(ex));
      })
      .finally(() => {
        if (!cancelled) setDone(true);
      });
    return () => {
      cancelled = true;
    };
  }, [id, needsFetch, fetchTrace]);
  if (loading && !t) return <Card><Running /></Card>;
  if (err && !t) return <><ErrorBanner error={err} /><Empty><Link href="/traces" className="g">Back to traces</Link></Empty></>;
  if (!t) return <Empty>Trace not found. <Link href="/traces" className="g">Back to traces</Link></Empty>;
  const traceProject = proj(t.pid);
  const snap = t.configSnapshot || {};
  const snapVer = t.pipelineVersion ?? traceProject?.version ?? 1;
  const snapChunk = snap.chunk_size ?? traceProject?.cfg.chunk ?? "—";
  const snapK = snap.top_k ?? traceProject?.cfg.k ?? "—";
  const snapModel = t.model ?? (typeof snap.model === "string" ? snap.model : traceProject?.cfg.model) ?? "default";
  return (<><PageHead project={traceProject?.name || "None"} title="Trace" sub={`${t.id} · ${t.ms}ms · ${t.provider}`} action={<Link href="/traces" className="btn">All traces</Link>} />
    <Card style={{ marginBottom: 14 }}><div className="cap" style={{ marginBottom: 4 }}>Config snapshot</div><div className="num" style={{ fontSize: 13.5 }}>Pipeline v{snapVer} · Chunk {String(snapChunk)} · Top-K {String(snapK)} · Model {String(snapModel)} · Mode {t.mode}</div></Card>
    <Card><h2 className="h2" style={{ marginBottom: 16 }}>Stage timeline</h2><div style={{ display: "grid", gap: 10 }}>{t.stages.map(([n, st, d]) => <div key={n} style={{ display: "grid", gridTemplateColumns: "minmax(120px,200px) 1fr 64px", gap: 14, alignItems: "center" }}><span style={{ fontSize: 14 }}>{n}</span><div className="bar"><i style={{ left: `${(st / Math.max(t.ms, 1)) * 100}%`, width: `${Math.max((d / Math.max(t.ms, 1)) * 100, 1.5)}%` }} /></div><span className="num cap" style={{ textAlign: "right" }}>{d}ms</span></div>)}</div></Card>
    <div className="grid eq" style={{ marginTop: 14 }}><Card><h2 className="h2" style={{ marginBottom: 12 }}>Retrieved chunks ({t.mode})</h2>{t.chunks.length ? t.chunks.map((c) => <div key={c.id} id={`chunk-${c.id}`} style={{ padding: "12px 0", borderBottom: "1px solid var(--line)" }}><div className="cap num">{c.id} · {c.src} · dense #{c.dense} · bm25 #{c.bm25} · fused {c.fused}</div><p style={{ marginTop: 4 }}>{c.text}</p></div>) : <Empty>No retrieval: the request was blocked.</Empty>}</Card>
      <Card><h2 className="h2" style={{ marginBottom: 12 }}>Prompt and answer</h2>{t.error && <p className="bad cap" style={{ marginBottom: 8 }}>Error: {t.error}</p>}<pre className="code">{t.redactedPrompt ? `${t.redactedPrompt}\n\n[ANSWER]\n${t.a}` : `User: ${t.q}\n\n${t.a}`}</pre></Card></div>
    {t.piiDetections && t.piiDetections.length > 0 && (
      <Card style={{ marginTop: 14 }}>
        <h2 className="h2" style={{ marginBottom: 10 }}>PII Masking Detections ({t.piiDetections.length})</h2>
        <div className="scroll">
          <table className="tbl">
            <thead>
              <tr><th>Source</th><th>Entity type</th><th>Span</th><th>Score</th><th>Recognizer</th><th>Masked text</th></tr>
            </thead>
            <tbody>
              {t.piiDetections.map((d, i) => (
                <tr key={i}>
                  <td className="cap">{d.source || "—"}</td>
                  <td className="num">{d.entity_type}</td>
                  <td className="num">{d.start}–{d.end}</td>
                  <td className="num">{d.score.toFixed(2)}</td>
                  <td className="cap">{d.recognizer_name || "—"}</td>
                  <td className="cap">{d.masked_text || "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    )}</>);
}
