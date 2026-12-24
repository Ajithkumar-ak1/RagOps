"use client";
import { useState } from "react";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Card, PageHead } from "@/components/ui";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { useApp } from "@/lib/store";
export default function Page() {
  const { s, saveSettings, saveProviderKeys, updateProfile } = useApp(), [name, setName] = useState(s.user?.name || ""), [email, setEmail] = useState(s.user?.email || ""), [g, setG] = useState(""), [m, setM] = useState(""), [ok, setOk] = useState(""), [err, setErr] = useState<AppErrorModel | null>(null);
  const flash = (t: string) => { setOk(t); setTimeout(() => setOk(""), 2200); };
  const runSafe = async (fn: () => Promise<void>, msg?: string) => { setErr(null); try { await fn(); if (msg) flash(msg); } catch (ex) { setErr(toAppError(ex)); } };
  return (<><PageHead title="Settings" sub="Profile, providers and demo controls." action={ok ? <span className="g p15">{ok}</span> : undefined} />
    <ErrorBanner error={err} onDismiss={() => setErr(null)} />
    <div className="grid eq">
    <Card><h2 className="h2" style={{ marginBottom: 14 }}>Profile</h2><form onSubmit={(e) => { e.preventDefault(); runSafe(() => updateProfile(name, email), "Profile saved"); }}><div className="field"><label htmlFor="sn">Name</label><input id="sn" className="in" value={name} onChange={(e) => setName(e.target.value)} /></div><div className="field"><label htmlFor="se">Email</label><input id="se" type="email" className="in" value={email} onChange={(e) => setEmail(e.target.value)} /></div><button className="btn p">Save changes</button></form></Card>
    <Card><h2 className="h2" style={{ marginBottom: 14 }}>Providers</h2><form onSubmit={(e) => { e.preventDefault(); runSafe(async () => { await saveProviderKeys(g, m); setG(""); setM(""); }, "Provider keys encrypted & saved"); }}><div className="field"><label htmlFor="gk">Groq API key {s.settings.hasGroqKey ? `(saved ••••${s.settings.groqLast4})` : ""}</label><input id="gk" type="password" className="in" value={g} onChange={(e) => setG(e.target.value)} autoComplete="off" placeholder={s.settings.hasGroqKey ? "Enter new key to replace" : "gsk_..."} /></div><div className="field"><label htmlFor="mk">Gemini API key {s.settings.hasGeminiKey ? `(saved ••••${s.settings.geminiLast4})` : ""}</label><input id="mk" type="password" className="in" value={m} onChange={(e) => setM(e.target.value)} autoComplete="off" placeholder={s.settings.hasGeminiKey ? "Enter new key to replace" : "AIza..."} /></div>
      <button className="btn p">Save keys</button><p className="cap" style={{ marginTop: 10 }}>Keys are encrypted at rest with Fernet on the backend and never returned.</p><p className="cap" style={{ marginTop: 8, color: "var(--warn, #d97706)" }}>Notice: Free-tier LLM providers (Groq / Gemini) may use submitted prompts and document excerpts to improve their models. Do not upload confidential or sensitive documents.</p></form></Card></div>
    <Card><h2 className="h2" style={{ marginBottom: 12 }}>Demo controls</h2><div className="row"><label className="row" style={{ cursor: "pointer" }}><input type="checkbox" checked={s.settings.simFail} onChange={(e) => runSafe(() => saveSettings({ simFail: e.target.checked }))} />Simulate Groq failure (new traces use Gemini fallback)</label></div></Card></>);
}
