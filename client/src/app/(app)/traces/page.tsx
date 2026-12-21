"use client";
import Link from "next/link";
import { useState } from "react";
import { Badge, Card, Empty, PageHead, ago } from "@/components/ui";
import { useApp } from "@/lib/store";
export default function Page() {
  const { s, activeProjectId, proj } = useApp(), activeProj = proj(activeProjectId), [f, setF] = useState("all"), [q, setQ] = useState(""), rows = s.traces.filter((t) => (!activeProjectId || t.pid === activeProjectId) && (f === "all" || t.status === f) && t.q.toLowerCase().includes(q.toLowerCase()));
  return (<><PageHead project={activeProj?.name || "None"} title="Traces" sub="Inspect every step of every RAG request." action={<><input className="in" style={{ width: 220, height: 40 }} placeholder="Filter by question" aria-label="Filter" value={q} onChange={(e) => setQ(e.target.value)} /><select className="in" style={{ width: 150, height: 40 }} aria-label="Status" value={f} onChange={(e) => setF(e.target.value)}><option value="all">All statuses</option><option value="ok">Success</option><option value="warn">Fallback</option><option value="bad">Blocked</option></select></>} />
    <Card>{rows.length ? <div className="scroll"><table className="tbl"><thead><tr><th>Trace</th><th>Question</th><th>Provider</th><th>Latency</th><th>Status</th><th>When</th></tr></thead><tbody>{rows.map((t) => <tr key={t.id}><td><Link className="num g" href={`/traces/${t.id}`}>{t.id.slice(0, 11)}</Link></td><td>{t.q}</td><td className="cap">{t.provider}</td><td className="num">{t.ms}ms</td><td><Badge tone={t.status}>{t.status === "ok" ? "Success" : t.status === "warn" ? "Fallback" : "Blocked"}</Badge></td><td className="cap">{ago(t.t)}</td></tr>)}</tbody></table></div> : <Empty>{s.traces.length ? "No traces match your filter." : "No traces yet. Ask a question in a project playground and it appears here."}</Empty>}</Card></>);
}
