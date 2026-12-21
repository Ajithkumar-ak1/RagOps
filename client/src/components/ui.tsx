"use client";
import Link from "next/link";
import { Moon, Sun } from "lucide-react";
export const Card = ({ children, className = "", style, id }: { children: React.ReactNode; className?: string; style?: React.CSSProperties; id?: string }) => <div id={id} className={`card ${className}`} style={style}>{children}</div>;
export const PageHead = ({ title, sub, project, action }: { title: string; sub?: string; project?: string; action?: React.ReactNode }) => (
  <div className="ph">
    <div>
      {project && <div className="cap" style={{ marginBottom: 4, fontWeight: 600 }}>Project: {project}</div>}
      <h1 className="h1">{title}</h1>
      {sub && <p className="cap p15">{sub}</p>}
    </div>
    <div className="row">{action}</div>
  </div>
);
export const Stat = ({ l, v, d }: { l: string; v: string; d?: string }) => <Card className="stat"><span className="cap">{l}</span><b>{v}</b>{d && <span className="cap num">{d}</span>}</Card>;
export const Badge = ({ tone, children }: { tone: "ok" | "warn" | "bad"; children: React.ReactNode }) => <span className={`badge ${tone}`}>{children}</span>;
export const Btn = ({ href, children, kind = "" }: { href: string; children: React.ReactNode; kind?: "p" | "a" | "" }) => <Link href={href} className={`btn ${kind}`}>{children}</Link>;
export const Empty = ({ children }: { children: React.ReactNode }) => <div className="empty">{children}</div>;
export const Running = () => <div className="prog" role="progressbar" aria-label="Running"><i /></div>;
export const ago = (t: number) => { const m = Math.round((Date.now() - t) / 6e4); return m < 1 ? "just now" : m < 60 ? `${m}m ago` : m < 1440 ? `${Math.round(m / 60)}h ago` : `${Math.round(m / 1440)}d ago`; };
export function Modal({ title, onClose, children, wide = false }: { title: string; onClose: () => void; children: React.ReactNode; wide?: boolean }) {
  return <div className="ovl" onClick={onClose}><div className="card" role="dialog" aria-label={title} style={wide ? { maxWidth: 740, maxHeight: "88vh", overflowY: "auto" } : undefined} onClick={(e) => e.stopPropagation()}><h2 className="h1" style={{ fontSize: 24, marginBottom: 18 }}>{title}</h2>{children}</div></div>;
}
export function ThemeToggle() {
  const flip = () => { const n = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = n; try { localStorage.setItem("ragops-theme", n); } catch {} };
  return <button className="btn" style={{ width: 40, padding: 0 }} aria-label="Toggle theme" onClick={flip}><Sun size={17} className="t-sun" /><Moon size={17} className="t-moon" /><style>{`[data-theme=dark] .t-moon{display:none}:root:not([data-theme=dark]) .t-sun{display:none}`}</style></button>;
}
