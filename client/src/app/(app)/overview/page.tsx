"use client";
import Link from "next/link";
import { Badge, Card, Empty, PageHead, Stat, ago } from "@/components/ui";
import { LineChart } from "@/components/Charts";
import { useApp } from "@/lib/store";
import { pct } from "@/lib/engine";
export default function Page() {
  const { s, activeProjectId, proj } = useApp(), activeProj = proj(activeProjectId), done = s.exps.filter((e) => e.status === "done").slice().reverse(), avg = done.length ? done.reduce((a, e) => a + e.faith, 0) / done.length : 0;
  const lat = s.traces.length ? Math.round(s.traces.reduce((a, t) => a + t.ms, 0) / s.traces.length) : 0;
  return (<><PageHead project={activeProj?.name || "None"} title={`Welcome, ${s.user?.name.split(" ")[0]}`} sub="What is happening across your RAG pipelines." />
    <div className="grid c4"><Stat l="Projects" v={String(s.projects.length)} /><Stat l="Experiments" v={String(s.exps.length)} /><Stat l="Avg faithfulness" v={avg ? pct(avg) : "–"} /><Stat l="Avg trace latency" v={lat ? lat + "ms" : "–"} d={`${s.traces.length} traces`} /></div>
    <div className="grid c2"><Card><h2 className="h2" style={{ marginBottom: 10 }}>Quality across experiments</h2>
      {done.length > 1 ? <LineChart labels={done.map((e) => e.name)} series={[{ name: "Faithfulness", color: "#8fd13a", vals: done.map((e) => e.faith) }, { name: "Recall", color: "#8d968e", vals: done.map((e) => e.rec) }]} /> : <Empty>Run two experiments to see a trend.</Empty>}</Card>
      <Card><h2 className="h2" style={{ marginBottom: 8 }}>Recent traces</h2>{s.traces.length ? <table className="tbl"><tbody>{s.traces.slice(0, 6).map((t) => <tr key={t.id}><td><Link href={`/traces/${t.id}`} className="num g">{t.id.slice(0, 11)}</Link><div className="cap">{ago(t.t)}</div></td><td style={{ textAlign: "right" }}><Badge tone={t.status}>{t.ms}ms</Badge></td></tr>)}</tbody></table> : <Empty>No traces yet. Ask a question in a project playground.</Empty>}</Card></div></>);
}
