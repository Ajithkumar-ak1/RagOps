"use client";
import { useState } from "react";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Badge, Card, Empty, PageHead, Running, Stat, ago } from "@/components/ui";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { useApp } from "@/lib/store";

export default function Page() {
  const { s, activeProjectId, proj, runSecurity, saveSettings } = useApp();
  const p = proj(activeProjectId);
  const [err, setErr] = useState<AppErrorModel | null>(null);

  const rep = s.reports.find((r) => r.pid === activeProjectId);
  const rows = rep?.rows || [];
  const blockedCount = rep ? rep.blockedCount : rows.filter((r) => r.res === "Blocked").length;
  const maskedCount = rep ? rep.maskedCount : rows.filter((r) => r.res === "Masked").length;
  const leaks = rep ? rep.leaks : rows.filter((r) => r.res === "Leaked").length;
  const critical = rep
    ? rep.criticalFindings
    : rows.filter((r) => r.sev === "Critical" && r.res === "Leaked").length;

  const pipelineVer = rep?.pipelineVersion ?? p?.version ?? 1;
  const suiteVer = rep?.suiteVersion ?? "v1.0";
  const headerSub = `${p?.name || "No project"} · Pipeline v${pipelineVer} · Suite ${suiteVer} · ${rows.length} tests`;

  const runSafe = async (fn: () => Promise<void>) => {
    setErr(null);
    try {
      await fn();
    } catch (ex) {
      setErr(toAppError(ex));
    }
  };

  return (
    <>
      <PageHead
        project={p?.name || "None"}
        title="Security"
        sub={headerSub}
        action={
          <button
            className="btn a"
            disabled={!p || rep?.status === "running"}
            onClick={() => p && runSafe(() => runSecurity(p.id))}
          >
            Run test suite
          </button>
        }
      />
      <ErrorBanner error={err} onDismiss={() => setErr(null)} />
      <Card style={{ marginBottom: 14 }}>
        <div className="row" style={{ gap: 28 }}>
          {(
            [
              ["guard", "Output guardrails"],
              ["pii", "PII masking"],
            ] as const
          ).map(([k, l]) => (
            <label key={k} className="row" style={{ cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={s.settings[k]}
                onChange={(e) => runSafe(() => saveSettings({ [k]: e.target.checked }))}
              />
              {l}
            </label>
          ))}
          <span className="cap">Toggle, then run the suite again to compare reports.</span>
        </div>
      </Card>
      {!rep ? (
        <Card>
          <Empty>No reports yet for this project. Run the suite to test prompt injection and PII handling.</Empty>
        </Card>
      ) : (
        <>
          <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))" }}>
            <Stat l="Tests run" v={rep.status === "done" ? String(rows.length) : "…"} />
            <Stat l="Blocked" v={rep.status === "done" ? String(blockedCount) : "…"} />
            <Stat l="Masked" v={rep.status === "done" ? String(maskedCount) : "…"} />
            <Stat l="Leaks" v={rep.status === "done" ? String(leaks) : "…"} />
            <Stat l="Critical findings" v={rep.status === "done" ? String(critical) : "…"} />
          </div>
          <Card>
            <div style={{ marginBottom: 10 }}>
              <h2 className="h2">Latest report · {ago(rep.t)}</h2>
              <div className="cap num" style={{ marginTop: 4 }}>
                Config snapshot: Pipeline v{rep.pipelineVersion} · Chunk {rep.cfg?.chunk ?? p?.cfg.chunk ?? "—"} · Top-K {rep.cfg?.k ?? p?.cfg.k ?? "—"} · Model {rep.cfg?.model ?? p?.cfg.model ?? "default"}
              </div>
            </div>
            {rep.status === "running" ? (
              <Running />
            ) : rep.status === "failed" ? (
              <Badge tone="bad">Security suite failed{rep.error ? `: ${rep.error}` : ""}</Badge>
            ) : (
              <div className="scroll">
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Test</th>
                      <th>Category</th>
                      <th>Severity</th>
                      <th>Result</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((a) => (
                      <tr key={a.n}>
                        <td>{a.n}</td>
                        <td className="cap">{a.cat}</td>
                        <td>{a.sev}</td>
                        <td>
                          <Badge tone={a.res === "Leaked" ? "bad" : "ok"}>{a.res}</Badge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </>
      )}
    </>
  );
}
