"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, FlaskConical, FolderKanban, Gauge, LayoutDashboard, Settings, ShieldCheck } from "lucide-react";
const items = [["/overview", "Overview", LayoutDashboard], ["/projects", "Projects", FolderKanban], ["/experiments", "Experiments", FlaskConical], ["/evaluations", "Evaluations", Gauge], ["/traces", "Traces", Activity], ["/security", "Security", ShieldCheck], ["/settings", "Settings", Settings]] as const;
export default function Sidebar() {
  const p = usePathname();
  return (<aside className="side"><Link href="/" className="logo"><span className="mk"><i /></span>RAGOps</Link>
    {items.map(([h, l, I]) => <Link key={h} href={h} className={`nav ${p.startsWith(h) ? "on" : ""}`}><I />{l}</Link>)}</aside>);
}
