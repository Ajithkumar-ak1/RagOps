"use client";
import Link from "next/link";
import { useParams, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { ConfirmModal } from "@/components/ConfirmModal";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Badge, Card, Empty, PageHead, Running } from "@/components/ui";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { Cfg, Mode, Trace, useApp } from "@/lib/store";

type PipelineVersionItem = {
  version: number;
  config: Record<string, unknown>;
  created_at: string;
};

type PendingChunkUpdate = {
  cfg: Cfg;
  rawPatch?: Record<string, unknown>;
};

function ProjectDetailInner() {
  const { id } = useParams<{ id: string }>();
  const searchParams = useSearchParams();
  const requestedVersionParam = searchParams.get("version");
  const requestedVersion = requestedVersionParam ? Number(requestedVersionParam) : undefined;

  const {
    proj,
    addDocs,
    delDoc,
    reprocessDoc,
    setCfg,
    listPipelineVersions,
    query,
    queryStream,
    runExp,
    s,
  } = useApp();
  const p = proj(id);

  const [q, setQ] = useState("");
  const [res, setRes] = useState<Trace | null>(null);
  const [streamingText, setStreamingText] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState<AppErrorModel | null>(null);
  const [delTarget, setDelTarget] = useState<{ id: string; name: string } | null>(null);
  const [delBusy, setDelBusy] = useState(false);
  const [versions, setVersions] = useState<PipelineVersionItem[]>([]);
  const [selectedVersion, setSelectedVersion] = useState<number | undefined>(
    requestedVersion && Number.isFinite(requestedVersion) ? requestedVersion : undefined,
  );
  const [pendingChunk, setPendingChunk] = useState<PendingChunkUpdate | null>(null);
  const [chunkBusy, setChunkBusy] = useState(false);

  const projectId = p?.id;
  const projectVersion = p?.version;

  useEffect(() => {
    if (!projectId) return;
    let active = true;
    listPipelineVersions(projectId)
      .then((items) => {
        if (!active) return;
        setVersions(items);
        setSelectedVersion((prev) => {
          if (prev && items.some((v) => v.version === prev)) return prev;
          return items[0]?.version ?? projectVersion;
        });
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [projectId, projectVersion, listPipelineVersions]);

  if (!p) {
    return (
      <Empty>
        Project not found.{" "}
        <Link href="/projects" className="g">
          Back to projects
        </Link>
      </Empty>
    );
  }

  const applyCfg = async (c: Cfg, rawPatch?: Record<string, unknown>) => {
    setErr(null);
    try {
      await setCfg(p.id, c, rawPatch);
      setSelectedVersion(p.version + 1);
    } catch (ex) {
      setErr(toAppError(ex));
    }
  };

  const upd = async (c: Partial<Cfg>, rawPatch?: Record<string, unknown>, isChunkChange = false) => {
    const nextCfg = { ...p.cfg, ...c };
    if (isChunkChange) {
      setPendingChunk({ cfg: nextCfg, rawPatch });
      return;
    }
    await applyCfg(nextCfg, rawPatch);
  };

  const ready = p.docs.some((d) => d.status === "ready");
  const ask = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!q.trim()) return;
    setErr(null);
    setRes(null);
    setStreamingText("");
    setBusy(true);
    try {
      setRes(
        await queryStream(p.id, q.trim(), selectedVersion, (delta) =>
          setStreamingText((prev) => prev + delta),
        ),
      );
    } catch {
      try {
        setRes(await query(p.id, q.trim(), selectedVersion));
      } catch (ex2) {
        setErr(toAppError(ex2, "Query failed."));
      }
    } finally {
      setBusy(false);
    }
  };
  const upload = async (files: File[]) => {
    setErr(null);
    try {
      await addDocs(p.id, files);
    } catch (ex) {
      setErr(toAppError(ex, "Upload failed."));
    }
  };
  const startExp = async () => {
    setErr(null);
    try {
      await runExp(p.id, p.cfg);
      setMsg("Experiment started. See it in Experiments.");
    } catch (ex) {
      setErr(toAppError(ex));
    }
  };

  const currentStrategy = String(p.rawCfg?.chunk_strategy ?? "recursive");
  const currentOverlap = Number(p.rawCfg?.chunk_overlap ?? 64);

  return (
    <>
      <PageHead
        project={p.name}
        title={p.name}
        sub="Documents, pipeline configuration and playground."
        action={
          <button className="btn a" onClick={startExp}>
            Run experiment
          </button>
        }
      />
      <ErrorBanner error={err} onDismiss={() => setErr(null)} />
      {msg && (
        <p className="cap p15 g" style={{ marginBottom: 12 }}>
          {msg}{" "}
          <Link href="/experiments" className="g" style={{ textDecoration: "underline" }}>
            Open
          </Link>
        </p>
      )}
      <div className="grid eq">
        <Card>
          <h2 className="h2" style={{ marginBottom: 12 }}>
            Documents
          </h2>
          <label className="drop cap p15">
            Click to upload PDF, TXT or Markdown
            <input
              type="file"
              multiple
              accept=".pdf,.txt,.md"
              hidden
              onChange={(e) => {
                const raw = Array.from(e.target.files || []);
                const badSize = raw.find((x) => x.size >= 10485760);
                const badExt = raw.find((x) => !/\.(pdf|txt|md)$/i.test(x.name));
                if (badExt) {
                  setErr({
                    title: "Unsupported file type",
                    message: `${badExt.name} is not a PDF, TXT, or Markdown file.`,
                    code: "unsupported_file_type",
                    status: 400,
                    category: "validation",
                    retryable: false,
                  });
                } else if (badSize) {
                  setErr({
                    title: "File too large",
                    message: `${badSize.name} exceeds the 10 MB upload limit.`,
                    code: "payload_too_large",
                    status: 413,
                    category: "payload",
                    retryable: false,
                  });
                } else if (raw.length) {
                  upload(raw);
                }
                e.target.value = "";
              }}
            />
          </label>
          <p className="cap" style={{ marginTop: 8, color: "var(--warn, #d97706)" }}>
            Notice: Free-tier LLM providers (Groq / Gemini) may use submitted prompts and document
            excerpts to improve their models. Do not upload confidential documents.
          </p>
          {p.docs.length ? (
            <table className="tbl">
              <tbody>
                {p.docs.map((d) => (
                  <tr key={d.id}>
                    <td>{d.name}</td>
                    <td className="num cap">
                      {d.status === "ready" ? (
                        `${d.chunks} chunks`
                      ) : d.status === "failed" ? (
                        "Failed"
                      ) : (
                        <Running />
                      )}
                    </td>
                    <td>
                      <Badge
                        tone={
                          d.status === "ready" ? "ok" : d.status === "failed" ? "bad" : "warn"
                        }
                      >
                        {d.status}
                      </Badge>
                    </td>
                    <td className="row" style={{ gap: 6, justifyContent: "flex-end" }}>
                      {d.status !== "ready" && d.status !== "processing" && (
                        <button
                          className="btn sm"
                          onClick={async () => {
                            setErr(null);
                            try {
                              await reprocessDoc(p.id, d.id);
                            } catch (ex) {
                              setErr(toAppError(ex));
                            }
                          }}
                        >
                          Reprocess
                        </button>
                      )}
                      <button
                        className="btn sm"
                        onClick={() => setDelTarget({ id: d.id, name: d.name })}
                        aria-label={`Delete ${d.name}`}
                      >
                        Remove
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <Empty>No documents yet.</Empty>
          )}
        </Card>
        <Card>
          <h2 className="h2" style={{ marginBottom: 14 }}>
            Pipeline configuration (v{p.version})
          </h2>
          <div className="grid eq" style={{ marginBottom: 0 }}>
            <div className="field">
              <label htmlFor="m">Retrieval mode</label>
              <select
                id="m"
                className="in"
                value={p.cfg.mode}
                onChange={(e) => upd({ mode: e.target.value as Mode })}
              >
                <option value="hybrid">Hybrid (dense + BM25, RRF)</option>
                <option value="dense">Dense</option>
                <option value="bm25">BM25</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="cs">Chunk strategy</label>
              <select
                id="cs"
                className="in"
                value={currentStrategy}
                onChange={(e) => upd({}, { chunk_strategy: e.target.value }, true)}
              >
                <option value="recursive">Recursive</option>
                <option value="fixed">Fixed</option>
                <option value="sentence">Sentence</option>
              </select>
            </div>
          </div>
          <div className="grid eq" style={{ marginBottom: 0 }}>
            <div className="field">
              <label htmlFor="c">Chunk size</label>
              <select
                id="c"
                className="in num"
                value={p.cfg.chunk}
                onChange={(e) => upd({ chunk: +e.target.value }, undefined, true)}
              >
                {[256, 512, 1024].map((v) => (
                  <option key={v}>{v}</option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="co">Chunk overlap</label>
              <select
                id="co"
                className="in num"
                value={currentOverlap}
                onChange={(e) => upd({}, { chunk_overlap: +e.target.value }, true)}
              >
                {[0, 32, 64, 128, 256]
                  .filter((v) => v < p.cfg.chunk)
                  .map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
              </select>
            </div>
          </div>
          <div className="field">
            <label htmlFor="k">Top K</label>
            <select
              id="k"
              className="in num"
              value={p.cfg.k}
              onChange={(e) => upd({ k: +e.target.value })}
            >
              {[3, 5, 8].map((v) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          </div>
          <p className="cap">
            Each change creates a new immutable pipeline version (v{p.version + 1}). Provider: Groq
            with Gemini fallback
            {s.settings.simFail ? " (failure simulation on)" : ""}.
          </p>
        </Card>
      </div>
      <Card id="playground">
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
          <h2 className="h2">Playground</h2>
          <div className="row" style={{ gap: 8 }}>
            <label htmlFor="pv" className="cap">
              Pipeline version
            </label>
            <select
              id="pv"
              className="in num"
              style={{ width: "auto", minWidth: 160 }}
              value={selectedVersion ?? p.version}
              onChange={(e) => setSelectedVersion(Number(e.target.value))}
            >
              {versions.length ? (
                versions.map((v) => (
                  <option key={v.version} value={v.version}>
                    v{v.version} · {String(v.config.retrieval_mode ?? "hybrid")} ·{" "}
                    {String(v.config.chunk_size ?? 512)}
                  </option>
                ))
              ) : (
                <option value={p.version}>v{p.version}</option>
              )}
            </select>
          </div>
        </div>
        <form className="row" onSubmit={ask}>
          <input
            className="in"
            style={{ flex: 1, minWidth: 220 }}
            value={q}
            onChange={(e) => setQ(e.target.value)}
            placeholder={ready ? "Ask a question about your documents" : "Upload a document first"}
            disabled={!ready}
            aria-label="Question"
          />
          <button className="btn p" disabled={!ready || busy}>
            {busy ? "Thinking" : "Ask"}
          </button>
        </form>
        {busy && (
          <div style={{ marginTop: 14 }}>
            {streamingText ? (
              <div>
                <pre className="code">{streamingText}</pre>
                <p className="cap" style={{ marginTop: 6 }}>Streaming response…</p>
              </div>
            ) : (
              <Running />
            )}
          </div>
        )}
        {res && !busy && (
          <div style={{ marginTop: 16 }}>
            <pre className="code">{res.a}</pre>
            {res.citations && res.citations.length > 0 && (
              <div className="row" style={{ gap: 8, marginTop: 10, flexWrap: "wrap" }}>
                {res.citations.map((c, idx) => (
                  <Link
                    key={`${c.chunk_id}-${idx}`}
                    href={`/traces/${res.id}#chunk-${c.chunk_id}`}
                    className="badge"
                    style={{ textDecoration: "none" }}
                  >
                    [{idx + 1}] {c.document_name} · chunk {c.chunk_index}
                  </Link>
                ))}
              </div>
            )}
            <p className="cap num" style={{ marginTop: 8 }}>
              {res.provider} · {res.ms}ms ·{" "}
              <Link href={`/traces/${res.id}`} className="g">
                Open trace {res.id.slice(0, 11)}
              </Link>
            </p>
          </div>
        )}
      </Card>
      <ConfirmModal
        open={Boolean(pendingChunk)}
        title="Re-process documents for chunking change?"
        message={`Changing chunk strategy, chunk size, or chunk overlap will create pipeline v${p.version + 1} and queue all project documents for re-processing. Existing chunks remain until each document is re-processed, at which point they are replaced with newly generated chunks.`}
        confirmLabel={`Create v${p.version + 1} & re-process`}
        busy={chunkBusy}
        onCancel={() => setPendingChunk(null)}
        onConfirm={async () => {
          if (!pendingChunk) return;
          setChunkBusy(true);
          await applyCfg(pendingChunk.cfg, pendingChunk.rawPatch);
          setChunkBusy(false);
          setPendingChunk(null);
        }}
      />
      <ConfirmModal
        open={Boolean(delTarget)}
        title="Remove document"
        message={`Remove "${delTarget?.name}"? This deletes the uploaded file and all of its indexed chunks.`}
        confirmLabel="Remove"
        busy={delBusy}
        onCancel={() => setDelTarget(null)}
        onConfirm={async () => {
          if (!delTarget) return;
          setDelBusy(true);
          setErr(null);
          try {
            await delDoc(p.id, delTarget.id);
          } catch (ex) {
            setErr(toAppError(ex));
          } finally {
            setDelBusy(false);
            setDelTarget(null);
          }
        }}
      />
    </>
  );
}

export default function Page() {
  return (
    <Suspense fallback={<Card><Running /></Card>}>
      <ProjectDetailInner />
    </Suspense>
  );
}
