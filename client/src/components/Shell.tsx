"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Activity, FlaskConical, FolderKanban, Gauge, LayoutDashboard, LogOut, Settings, ShieldCheck } from "lucide-react";
import { useApp } from "@/lib/store";
import { ConfirmModal } from "./ConfirmModal";
import { ErrorBanner } from "./ErrorBanner";
import { ThemeToggle } from "./ui";
const items = [["/overview", "Overview", LayoutDashboard], ["/projects", "Projects", FolderKanban], ["/experiments", "Experiments", FlaskConical], ["/evaluations", "Evaluations", Gauge], ["/traces", "Traces", Activity], ["/security", "Security", ShieldCheck], ["/settings", "Settings", Settings]] as const;
export default function Shell({ children }: { children: React.ReactNode }) {
  const p = usePathname(), r = useRouter(), { s, ready, waking, logout, lastError, clearError, reload, activeProjectId, setActiveProjectId } = useApp();
  const [confirmOut, setConfirmOut] = useState(false), [busyOut, setBusyOut] = useState(false);
  useEffect(() => { if (ready && !s.user) r.replace("/login"); }, [ready, s.user, r]);
  if (!ready || !s.user) return <div className="auth"><div style={{ textAlign: "center" }}><div className="prog" style={{ width: 200, margin: "0 auto" }}><i /></div>{waking && <p className="cap" style={{ marginTop: 12 }}>Waking up the server… (cold start may take up to 50s)</p>}</div></div>;
  const ini = s.user.name.split(" ").map((x) => x[0]).join("").slice(0, 2).toUpperCase();
  const isProjectScoped =
    p.startsWith("/projects/") ||
    p.startsWith("/experiments") ||
    p.startsWith("/evaluations") ||
    p.startsWith("/traces") ||
    p.startsWith("/security");
  const handleProjectSwitch = (nextId: string) => {
    setActiveProjectId(nextId);
    if (p.startsWith("/projects/") && nextId) {
      r.push(`/projects/${nextId}`);
    }
  };
  return (<div className="shell"><aside className="side"><Link href="/" className="logo"><span className="mk"><i /></span>RAGOps</Link>
    {items.map(([h, l, I]) => <Link key={h} href={h} className={`nav ${p.startsWith(h) ? "on" : ""}`}><I />{l}</Link>)}
    <span style={{ flex: 1 }} /><button className="nav" style={{ background: "none", border: 0, cursor: "pointer" }} onClick={() => setConfirmOut(true)}><LogOut />Sign out</button></aside>
    <div><header className="top">{isProjectScoped && <div className="row" style={{ gap: 8 }}><span className="cap" style={{ fontWeight: 500 }}>Project</span><select className="in" style={{ width: 220, height: 38 }} aria-label="Active project" value={activeProjectId} onChange={(e) => handleProjectSwitch(e.target.value)} disabled={s.projects.length === 0}>{s.projects.length ? s.projects.map((pr) => <option key={pr.id} value={pr.id}>{pr.name}</option>) : <option value="">No projects</option>}</select></div>}<input className="search" placeholder="Search is a demo placeholder" aria-label="Search" /><span style={{ flex: 1 }} /><ThemeToggle /><span className="mk" style={{ borderRadius: 99, width: 38, height: 38, fontWeight: 600, color: "#0b0e0c", fontSize: 13 }} title={s.user.email}>{ini}</span></header>
      <main className="page">
        <ErrorBanner error={lastError} onDismiss={clearError} onRetry={() => { clearError(); reload().catch(() => {}); }} />
        {children}
      </main></div>
    <ConfirmModal
      open={confirmOut}
      title="Sign out"
      message="Are you sure you want to sign out of RAGOps?"
      confirmLabel="Sign out"
      busy={busyOut}
      onCancel={() => setConfirmOut(false)}
      onConfirm={async () => {
        setBusyOut(true);
        try {
          await logout();
          setConfirmOut(false);
          r.push("/");
        } finally {
          setBusyOut(false);
        }
      }}
    />
  </div>);
}
