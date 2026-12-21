"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { ConfirmModal } from "@/components/ConfirmModal";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Badge, Card, Empty, Modal, PageHead, ago } from "@/components/ui";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { Mode, Project, useApp } from "@/lib/store";

type EditDraft = {
  id: string;
  name: string;
  origName: string;
  version: number;
  strategy: string;
  origStrategy: string;
  chunk: number;
  origChunk: number;
  overlap: number;
  origOverlap: number;
  mode: Mode;
  k: number;
};

export default function Page() {
  const { s, activeProjectId, proj, addProject, renameProject, setCfg, delProject } = useApp();
  const activeProj = proj(activeProjectId);
  const r = useRouter();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [edit, setEdit] = useState<EditDraft | null>(null);
  const [confirmChunk, setConfirmChunk] = useState(false);
  const [saveBusy, setSaveBusy] = useState(false);
  const [delTarget, setDelTarget] = useState<Project | null>(null);
  const [delBusy, setDelBusy] = useState(false);
  const [err, setErr] = useState<AppErrorModel | null>(null);

  const run = async (fn: () => Promise<void>) => {
    setErr(null);
    try {
      await fn();
    } catch (ex) {
      setErr(toAppError(ex));
    }
  };

  const startEdit = (p: Project) => {
    const strategy = String(p.rawCfg?.chunk_strategy ?? "recursive");
    const overlap = Number(p.rawCfg?.chunk_overlap ?? 64);
    setEdit({
      id: p.id,
      name: p.name,
      origName: p.name,
      version: p.version,
      strategy,
      origStrategy: strategy,
      chunk: p.cfg.chunk,
      origChunk: p.cfg.chunk,
      overlap,
      origOverlap: overlap,
      mode: p.cfg.mode,
      k: p.cfg.k,
    });
  };

  const commitEdit = async () => {
    if (!edit) return;
    setSaveBusy(true);
    await run(async () => {
      if (edit.name.trim() && edit.name.trim() !== edit.origName) {
        await renameProject(edit.id, edit.name.trim());
      }
      await setCfg(
        edit.id,
        { mode: edit.mode, chunk: edit.chunk, k: edit.k },
        { chunk_strategy: edit.strategy, chunk_overlap: edit.overlap },
      );
      setConfirmChunk(false);
      setEdit(null);
    });
    setSaveBusy(false);
  };

  const chunkChanged =
    edit !== null &&
    (edit.chunk !== edit.origChunk ||
      edit.overlap !== edit.origOverlap ||
      edit.strategy !== edit.origStrategy);

  const delSummary = delTarget
    ? (() => {
        const docs = delTarget.docs.length;
        const traces = s.traces.filter((t) => t.pid === delTarget.id).length;
        const exps = s.exps.filter((e) => e.pid === delTarget.id).length;
        const evals = s.evals.filter((e) => e.pid === delTarget.id).length;
        const reps = s.reports.filter((rp) => rp.pid === delTarget.id).length;
        return `Delete "${delTarget.name}"? This permanently removes ${docs} document(s) (and their indexed chunks), ${traces} trace(s), ${exps} experiment(s), ${evals} evaluation(s), and ${reps} security report(s).`;
      })()
    : "";

  return (
    <>
      <PageHead
        project={activeProj?.name || "None"}
        title="Projects"
        sub="Manage RAG projects, documents and pipelines."
        action={
          <button className="btn a" onClick={() => setOpen(true)}>
            New project
          </button>
        }
      />
      <ErrorBanner error={err} onDismiss={() => setErr(null)} />
      <Card>
        {s.projects.length ? (
          <div className="scroll">
            <table className="tbl">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Documents</th>
                  <th>Pipeline</th>
                  <th>Created</th>
                  <th>Status</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {s.projects.map((p) => {
                  const busy = p.docs.some((d) => d.status === "processing");
                  return (
                    <tr key={p.id}>
                      <td>
                        <Link href={`/projects/${p.id}`} style={{ fontWeight: 600 }}>
                          {p.name}
                        </Link>
                      </td>
                      <td className="num">{p.docs.length}</td>
                      <td className="num cap">
                        v{p.version} · {p.cfg.mode} · {p.cfg.chunk} · k{p.cfg.k}
                      </td>
                      <td className="cap">{ago(p.created)}</td>
                      <td>
                        <Badge tone={busy ? "warn" : p.docs.length ? "ok" : "warn"}>
                          {busy ? "Indexing" : p.docs.length ? "Ready" : "No documents"}
                        </Badge>
                      </td>
                      <td className="row" style={{ gap: 6, justifyContent: "flex-end" }}>
                        <Link
                          href={`/projects/${p.id}?version=${p.version}#playground`}
                          className="btn sm"
                        >
                          Run query
                        </Link>
                        <button className="btn sm" onClick={() => startEdit(p)}>
                          Edit
                        </button>
                        <button className="btn sm" onClick={() => setDelTarget(p)}>
                          Delete
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty>No projects yet. Create one to upload documents.</Empty>
        )}
      </Card>

      {open && (
        <Modal title="New project" onClose={() => setOpen(false)}>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (name.trim()) {
                run(async () => {
                  const id = await addProject(name.trim());
                  setOpen(false);
                  r.push(`/projects/${id}`);
                });
              }
            }}
          >
            <div className="field">
              <label htmlFor="pn">Project name</label>
              <input
                id="pn"
                className="in"
                autoFocus
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Customer support RAG"
              />
            </div>
            <div className="row">
              <button className="btn a">Create project</button>
              <button type="button" className="btn" onClick={() => setOpen(false)}>
                Cancel
              </button>
            </div>
          </form>
        </Modal>
      )}

      {edit && (
        <Modal
          title={`Edit pipeline (v${edit.version} -> v${edit.version + 1})`}
          onClose={() => !saveBusy && setEdit(null)}
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (chunkChanged) {
                setConfirmChunk(true);
              } else {
                commitEdit();
              }
            }}
          >
            <div className="field">
              <label htmlFor="epn">Project name</label>
              <input
                id="epn"
                className="in"
                value={edit.name}
                onChange={(e) => setEdit({ ...edit, name: e.target.value })}
              />
            </div>
            <div className="grid eq" style={{ marginBottom: 0 }}>
              <div className="field">
                <label htmlFor="es">Chunk strategy</label>
                <select
                  id="es"
                  className="in"
                  value={edit.strategy}
                  onChange={(e) => setEdit({ ...edit, strategy: e.target.value })}
                >
                  <option value="recursive">Recursive</option>
                  <option value="fixed">Fixed</option>
                  <option value="sentence">Sentence</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="ec">Chunk size</label>
                <select
                  id="ec"
                  className="in num"
                  value={edit.chunk}
                  onChange={(e) => {
                    const nextChunk = +e.target.value;
                    setEdit({
                      ...edit,
                      chunk: nextChunk,
                      overlap: Math.min(edit.overlap, nextChunk - 1),
                    });
                  }}
                >
                  {[256, 512, 1024].map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div className="grid eq" style={{ marginBottom: 0 }}>
              <div className="field">
                <label htmlFor="eo">Chunk overlap</label>
                <input
                  id="eo"
                  type="number"
                  min={0}
                  max={edit.chunk - 1}
                  className="in num"
                  value={edit.overlap}
                  onChange={(e) =>
                    setEdit({
                      ...edit,
                      overlap: Math.max(0, Math.min(edit.chunk - 1, Number(e.target.value) || 0)),
                    })
                  }
                />
              </div>
              <div className="field">
                <label htmlFor="em">Retrieval mode</label>
                <select
                  id="em"
                  className="in"
                  value={edit.mode}
                  onChange={(e) => setEdit({ ...edit, mode: e.target.value as Mode })}
                >
                  <option value="hybrid">Hybrid</option>
                  <option value="dense">Dense</option>
                  <option value="bm25">BM25</option>
                </select>
              </div>
            </div>
            <div className="field">
              <label htmlFor="ek">Top K</label>
              <select
                id="ek"
                className="in num"
                value={edit.k}
                onChange={(e) => setEdit({ ...edit, k: +e.target.value })}
              >
                {[3, 5, 8].map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            </div>
            <p className="cap" style={{ marginBottom: 14 }}>
              Saving creates immutable pipeline version v{edit.version + 1} without modifying v
              {edit.version}.
            </p>
            <div className="row">
              <button className="btn a" disabled={saveBusy}>
                {saveBusy ? "Saving..." : `Save as v${edit.version + 1}`}
              </button>
              <button
                type="button"
                className="btn"
                disabled={saveBusy}
                onClick={() => setEdit(null)}
              >
                Cancel
              </button>
            </div>
          </form>
        </Modal>
      )}

      <ConfirmModal
        open={confirmChunk}
        title="Re-process documents for chunking change?"
        message={`Changing chunk strategy, chunk size, or chunk overlap will create pipeline v${(edit?.version ?? 1) + 1} and queue all project documents for re-processing. Existing chunks remain until each document is re-processed, at which point they are replaced with newly generated chunks.`}
        confirmLabel={`Create v${(edit?.version ?? 1) + 1} & re-process`}
        busy={saveBusy}
        onCancel={() => setConfirmChunk(false)}
        onConfirm={commitEdit}
      />

      <ConfirmModal
        open={Boolean(delTarget)}
        title="Delete project"
        message={delSummary}
        confirmLabel="Delete project"
        busy={delBusy}
        onCancel={() => setDelTarget(null)}
        onConfirm={async () => {
          if (!delTarget) return;
          setDelBusy(true);
          await run(() => delProject(delTarget.id));
          setDelBusy(false);
          setDelTarget(null);
        }}
      />
    </>
  );
}
