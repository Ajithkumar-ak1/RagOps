"use client";
import { useState } from "react";
import { ConfirmModal } from "@/components/ConfirmModal";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Badge, Card, Empty, Modal, PageHead, Running, ago } from "@/components/ui";
import { Bars } from "@/components/Charts";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { pct } from "@/lib/engine";
import { Cfg, Exp, Mode, useApp } from "@/lib/store";

const statusLabel = (st: Exp["status"]) =>
  st === "done" ? "finished" : st;

const statusTone = (st: Exp["status"]): "ok" | "warn" | "bad" =>
  st === "done" ? "ok" : st === "failed" ? "bad" : "warn";

const uniqueRunName = (e: Exp) => `${e.name} · ${e.id.slice(-6)}`;

export default function Page() {
  const { s, activeProjectId, proj, runExp, runSweep, delExp } = useApp();
  const activeProj = proj(activeProjectId);

  const [sel, setSel] = useState<string[]>([]);
  const [open, setOpen] = useState(false);
  const [pid, setPid] = useState(activeProjectId);
  const [datasetId, setDatasetId] = useState("");
  const [cfg, setCfg] = useState<Cfg>({ chunk: 512, mode: "hybrid", k: 5 });
  const [detailExp, setDetailExp] = useState<Exp | null>(null);
  const [delTarget, setDelTarget] = useState<{ id: string; name: string } | null>(null);
  const [delBusy, setDelBusy] = useState(false);
  const [err, setErr] = useState<AppErrorModel | null>(null);

  const formPid = pid || activeProjectId;
  const formProjectDatasets = s.datasets.filter((d) => d.pid === formPid);
  const effectiveDatasetId = formProjectDatasets.some((d) => d.id === datasetId)
    ? datasetId
    : formProjectDatasets[0]?.id || "";

  const exps = s.exps.filter((e) => !activeProjectId || e.pid === activeProjectId);
  const chosen = exps.filter((e) => sel.includes(e.id) && e.status === "done");
  const best = chosen.length > 1 ? chosen.reduce((a, b) => (b.faith > a.faith ? b : a)).id : "";

  const runSafe = async (fn: () => Promise<unknown>) => {
    setErr(null);
    try {
      await fn();
    } catch (ex) {
      setErr(toAppError(ex));
    }
  };

  const sweep = () => {
    if (!activeProjectId) return;
    const activeDs = s.datasets.find((d) => d.pid === activeProjectId)?.id || null;
    runSafe(() => runSweep(activeProjectId, [256, 512], ["dense", "hybrid"], [5], activeDs));
  };

  const projectName = (projectId: string) => proj(projectId)?.name || projectId.slice(0, 8);
  const datasetLabel = (e: Exp) =>
    e.datasetName || s.datasets.find((d) => d.id === e.datasetId)?.name || "Default probe questions";

  return (
    <>
      <PageHead
        project={activeProj?.name || "None"}
        title="Experiments"
        sub="Compare configurations on the same dataset. Select two or more rows."
        action={
          <>
            <button className="btn" onClick={sweep} disabled={!activeProjectId}>
              Run sweep (4 runs)
            </button>
            <button
              className="btn a"
              onClick={() => {
                setPid(activeProjectId);
                setDatasetId(s.datasets.find((d) => d.pid === activeProjectId)?.id || "");
                setOpen(true);
              }}
              disabled={!activeProjectId}
            >
              New experiment
            </button>
          </>
        }
      />
      <ErrorBanner error={err} onDismiss={() => setErr(null)} />
      <Card>
        <h2 className="h2" style={{ marginBottom: 10 }}>
          Comparison
        </h2>
        {chosen.length > 1 ? (
          <Bars
            names={chosen.map((e) => uniqueRunName(e))}
            groups={[
              { name: "Faithfulness", color: "#b8f45b", vals: chosen.map((e) => e.faith) },
              { name: "Relevancy", color: "#6b8f3a", vals: chosen.map((e) => e.rel) },
              { name: "Recall", color: "#8d968e", vals: chosen.map((e) => e.rec) },
            ]}
          />
        ) : (
          <Empty>Select at least two finished runs below to compare them.</Empty>
        )}
      </Card>

      <Card style={{ marginTop: 14 }}>
        <div className="scroll">
          <table className="tbl">
            <thead>
              <tr>
                <th />
                <th>Run</th>
                <th>Project</th>
                <th>Pipeline</th>
                <th>Dataset</th>
                <th>Status</th>
                <th>Mode</th>
                <th>Chunk</th>
                <th>Top K</th>
                <th>Faithfulness</th>
                <th>Recall</th>
                <th>Latency</th>
                <th>Tokens</th>
                <th>When</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {exps.map((e) => (
                <tr key={e.id} style={{ cursor: "pointer" }} onClick={() => setDetailExp(e)}>
                  <td onClick={(ev) => ev.stopPropagation()}>
                    <input
                      type="checkbox"
                      aria-label={`Select ${uniqueRunName(e)}`}
                      checked={sel.includes(e.id)}
                      disabled={e.status !== "done"}
                      onChange={() =>
                        setSel((v) => (v.includes(e.id) ? v.filter((x) => x !== e.id) : [...v, e.id]))
                      }
                    />
                  </td>
                  <td style={{ fontWeight: 600 }}>
                    {uniqueRunName(e)} {best === e.id && <Badge tone="ok">Best</Badge>}
                  </td>
                  <td>{projectName(e.pid)}</td>
                  <td className="num">v{e.pipelineVersion}</td>
                  <td>{datasetLabel(e)}</td>
                  <td>
                    <Badge tone={statusTone(e.status)}>{statusLabel(e.status)}</Badge>
                    {e.status === "failed" && e.error && (
                      <div className="cap bad" style={{ marginTop: 4, maxWidth: 220 }}>
                        {e.error}
                      </div>
                    )}
                  </td>
                  <td>{e.cfg.mode}</td>
                  <td className="num">{e.cfg.chunk}</td>
                  <td className="num">{e.cfg.k}</td>
                  {e.status === "running" || e.status === "queued" ? (
                    <td colSpan={4}>
                      <Running />
                      <div className="cap" style={{ marginTop: 4 }}>
                        {e.currentStep || (e.status === "queued" ? "Queued…" : "Starting…")}
                      </div>
                    </td>
                  ) : e.status === "failed" ? (
                    <>
                      <td className="num bad">failed</td>
                      <td className="num bad">failed</td>
                      <td className="num bad">failed</td>
                      <td className="num bad">failed</td>
                    </>
                  ) : (
                    <>
                      <td className="num">{pct(e.faith)}</td>
                      <td className="num">{pct(e.rec)}</td>
                      <td className="num">{e.lat}ms</td>
                      <td className="num">{e.tok}</td>
                    </>
                  )}
                  <td className="cap">{ago(e.t)}</td>
                  <td onClick={(ev) => ev.stopPropagation()}>
                    <div className="row" style={{ gap: 6 }}>
                      <button className="btn sm" onClick={() => setDetailExp(e)}>
                        Details
                      </button>
                      <button
                        className="btn sm"
                        onClick={() => setDelTarget({ id: e.id, name: uniqueRunName(e) })}
                      >
                        Delete
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      {open && (
        <Modal title="New experiment" onClose={() => setOpen(false)}>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setOpen(false);
              runSafe(() => runExp(formPid, cfg, undefined, effectiveDatasetId || null));
            }}
          >
            <div className="field">
              <label htmlFor="xp">Project</label>
              <select
                id="xp"
                className="in"
                value={formPid}
                onChange={(e) => setPid(e.target.value)}
              >
                {s.projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="xds">Dataset</label>
              <select
                id="xds"
                className="in"
                value={effectiveDatasetId}
                onChange={(e) => setDatasetId(e.target.value)}
              >
                {formProjectDatasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.testCases.length} questions)
                  </option>
                ))}
                <option value="">Auto / Default probe questions</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="xm">Retrieval mode</label>
              <select
                id="xm"
                className="in"
                value={cfg.mode}
                onChange={(e) => setCfg({ ...cfg, mode: e.target.value as Mode })}
              >
                <option value="hybrid">Hybrid</option>
                <option value="dense">Dense</option>
                <option value="bm25">BM25</option>
              </select>
            </div>
            <div className="grid eq" style={{ marginBottom: 0 }}>
              <div className="field">
                <label htmlFor="xc">Chunk size</label>
                <select
                  id="xc"
                  className="in"
                  value={cfg.chunk}
                  onChange={(e) => setCfg({ ...cfg, chunk: +e.target.value })}
                >
                  {[256, 512, 1024].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="xk">Top K</label>
                <select
                  id="xk"
                  className="in"
                  value={cfg.k}
                  onChange={(e) => setCfg({ ...cfg, k: +e.target.value })}
                >
                  {[3, 5, 8].map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </div>
            </div>
            <div className="row">
              <button className="btn a">Run experiment</button>
              <button type="button" className="btn" onClick={() => setOpen(false)}>
                Cancel
              </button>
            </div>
          </form>
        </Modal>
      )}

      {detailExp && (
        <Modal title={`Run: ${uniqueRunName(detailExp)}`} onClose={() => setDetailExp(null)} wide>
          <div className="grid eq" style={{ marginBottom: 14 }}>
            <Card>
              <div className="cap">Context</div>
              <div style={{ marginTop: 6, display: "grid", gap: 4 }}>
                <div>
                  <strong>Project:</strong> {projectName(detailExp.pid)}
                </div>
                <div>
                  <strong>Dataset:</strong> {datasetLabel(detailExp)}
                </div>
                <div>
                  <strong>Status:</strong>{" "}
                  <Badge tone={statusTone(detailExp.status)}>{statusLabel(detailExp.status)}</Badge>
                </div>
                {(detailExp.status === "running" || detailExp.status === "queued") && detailExp.currentStep && (
                  <div className="cap">
                    <strong>Current step:</strong> {detailExp.currentStep}
                  </div>
                )}
                {detailExp.status === "failed" && detailExp.error && (
                  <div className="bad cap">
                    <strong>Error:</strong> {detailExp.error}
                  </div>
                )}
              </div>
            </Card>
            <Card>
              <div className="cap">Config snapshot</div>
              <div className="num" style={{ marginTop: 6, display: "grid", gap: 4, fontSize: 13.5 }}>
                <div>Pipeline version: v{detailExp.pipelineVersion}</div>
                <div>Chunk size: {detailExp.cfg.chunk}</div>
                <div>Top-K: {detailExp.cfg.k}</div>
                <div>Model: {detailExp.cfg.model || "default"}</div>
                <div>Retrieval mode: {detailExp.cfg.mode}</div>
              </div>
            </Card>
          </div>
          <Card>
            <div className="cap" style={{ marginBottom: 8 }}>
              Metrics
            </div>
            {detailExp.status === "failed" ? (
              <Badge tone="bad">failed{detailExp.error ? ` — ${detailExp.error}` : ""}</Badge>
            ) : detailExp.status !== "done" ? (
              <Running />
            ) : (
              <div className="grid c4" style={{ marginBottom: 0 }}>
                <div>
                  <div className="cap">Faithfulness</div>
                  <div className="num" style={{ fontWeight: 600 }}>{pct(detailExp.faith)}</div>
                </div>
                <div>
                  <div className="cap">Relevancy</div>
                  <div className="num" style={{ fontWeight: 600 }}>{pct(detailExp.rel)}</div>
                </div>
                <div>
                  <div className="cap">Recall</div>
                  <div className="num" style={{ fontWeight: 600 }}>{pct(detailExp.rec)}</div>
                </div>
                <div>
                  <div className="cap">Latency / Tokens</div>
                  <div className="num" style={{ fontWeight: 600 }}>
                    {detailExp.lat}ms · {detailExp.tok}
                  </div>
                </div>
              </div>
            )}
          </Card>
        </Modal>
      )}

      <ConfirmModal
        open={Boolean(delTarget)}
        title="Delete experiment"
        message={`Delete experiment "${delTarget?.name}"? This action cannot be undone.`}
        confirmLabel="Delete"
        busy={delBusy}
        onCancel={() => setDelTarget(null)}
        onConfirm={async () => {
          if (!delTarget) return;
          setDelBusy(true);
          setSel((v) => v.filter((x) => x !== delTarget.id));
          await runSafe(() => delExp(delTarget.id));
          setDelBusy(false);
          setDelTarget(null);
        }}
      />
    </>
  );
}
