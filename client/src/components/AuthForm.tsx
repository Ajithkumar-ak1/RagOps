"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { ErrorBanner } from "./ErrorBanner";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { useApp } from "@/lib/store";
export default function AuthForm({ mode }: { mode: "login" | "register" }) {
  const reg = mode === "register", r = useRouter(), { login, register, waking } = useApp(), [err, setErr] = useState<AppErrorModel | null>(null), [busy, setBusy] = useState(false);
  const submit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault(); setErr(null);
    const f = new FormData(e.currentTarget), email = String(f.get("email")), pw = String(f.get("password")), name = String(f.get("name") || email.split("@")[0]);
    if (pw.length < 10) return setErr({ title: "Invalid password", message: "Password must be at least 10 characters.", code: "validation_error", status: 422, category: "validation", retryable: false });
    setBusy(true);
    try {
      if (reg) await register(name, email, pw);
      else await login(email, pw);
      r.push("/overview");
    } catch (ex) {
      setErr(toAppError(ex, "Authentication failed."));
    } finally {
      setBusy(false);
    }
  };
  return (<main className="auth"><form className="card" onSubmit={submit}>
    <Link href="/" className="logo" style={{ padding: "0 0 24px" }}><span className="mk"><i /></span>RAGOps</Link>
    <h1 className="h1">{reg ? "Create your account" : "Welcome back"}</h1><p className="cap p15" style={{ margin: "6px 0 24px" }}>{reg ? "Start measuring your RAG pipeline." : "Sign in to continue to your workbench."}</p>
    {reg && <div className="field"><label htmlFor="n">Name</label><input id="n" className="in" name="name" autoComplete="name" required /></div>}
    <div className="field"><label htmlFor="e">Email</label><input id="e" className="in" type="email" name="email" autoComplete="email" required /></div>
    <div className="field"><label htmlFor="p">Password</label><input id="p" className="in" type="password" name="password" autoComplete={reg ? "new-password" : "current-password"} required /></div>
    <ErrorBanner error={err} onDismiss={() => setErr(null)} />
    {waking && <p className="cap" style={{ marginBottom: 12, color: "var(--warn, #d97706)" }}>Waking up the server… (cold start may take up to 50s)</p>}
    <button className="btn a" disabled={busy} style={{ width: "100%", height: 44 }}>{busy ? (waking ? "Waking up server…" : "Signing in…") : reg ? "Create account" : "Sign in"}</button>
    <p className="cap p15" style={{ marginTop: 18, textAlign: "center" }}>{reg ? "Have an account? " : "New here? "}<Link href={reg ? "/login" : "/register"} className="g">{reg ? "Sign in" : "Create an account"}</Link></p></form></main>);
}
