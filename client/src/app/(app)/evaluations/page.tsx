"use client";
import { useEffect, useMemo, useState } from "react";
import { ConfirmModal } from "@/components/ConfirmModal";
import { DatasetModal } from "@/components/DatasetModal";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Badge, Card, Empty, PageHead, Stat, ago } from "@/components/ui";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { pct } from "@/lib/engine";
import { Ev, EvaluationEstimate, useApp } from "@/lib/store";

const avg = (e: Ev, k: "f" | "r" | "p") => {
  const vals = e.rows.map((x) => x[k]).filter((v): v is number => v !== null && v !== undefined);
  return vals.length ? vals.reduce((a, x) => a + x, 0) / vals.length : 0;
};

const AUTO_DATASET = "__auto__";
const ALL_METRICS = [
  { id: "faithfulness", label: "Faithfulness" },
  { id: "answer_relevancy", label: "Answer relevancy" },
  { id: "context_precision", label: "Context precision" },
  { id: "context_recall", label: "Context recall" },
];

export default function Page() {
  const {
    s,
    activeProjectId,
    proj,
    listPipelineVersions,
    estimateEval,
    runEval,
    resumeEval,
    cancelEval,
    setBaseline,
    delEval,
    deleteDataset,
  } = useApp();
  const p = proj(activeProjectId);
  const projectDatasets = s.datasets.filter((d) => d.pid === activeProjectId);

  const [pipelineVersions, setPipelineVersions] = useState<number[]>([]);
  const [selectedVersion, setSelectedVersion] = useState<number | undefined>(undefined);
  const [datasetChoice, setDatasetChoice] = useState<string>("");
  const [runScope, setRunScope] = useState<"all" | "sample" | "categories">("all");
  const [sampleSize, setSampleSize] = useState<number>(10);
  const [selectedCategories, setSelectedCategories] = useState<string[]>([]);
  const [selectedMetrics, setSelectedMetrics] = useState<string[]>([
    "faithfulness",
    "answer_relevancy",
  ]);
  const [estimate, setEstimate] = useState<EvaluationEstimate | null>(null);
  const [pick, setPick] = useState("");
  const [dsModalOpen, setDsModalOpen] = useState(false);
  const [delDsOpen, setDelDsOpen] = useState(false);
  const [delId, setDelId] = useState<string | null>(null);
  const [delBusy, setDelBusy] = useState(false);
  const [err, setErr] = useState<AppErrorModel | null>(null);

  useEffect(() => {
    if (!p?.id) return;
    let active = true;
    listPipelineVersions(p.id)
      .then((items) => {
        if (!active) return;
        const vers = items.map((v) => v.version);
        setPipelineVersions(vers);
        setSelectedVersion(vers[0] ?? p.version);
      })
      .catch(() => {
        if (active) setSelectedVersion(p.version);
      });
    return () => {
      active = false;
    };
  }, [p?.id, p?.version, listPipelineVersions]);

  const effectiveDatasetChoice =
    datasetChoice === AUTO_DATASET || projectDatasets.some((d) => d.id === datasetChoice)
      ? datasetChoice
      : projectDatasets[0]?.id || AUTO_DATASET;

  const selectedDataset = projectDatasets.find((d) => d.id === effectiveDatasetChoice) || null;
  const availableCategories = useMemo(() => {
    if (!selectedDataset) return [];
    const cats = new Set<string>();
    for (const tc of selectedDataset.testCases) {
      if (tc.category) cats.add(tc.category);
    }
    return Array.from(cats).sort();
  }, [selectedDataset]);

  useEffect(() => {
    if (!p?.id || effectiveDatasetChoice === AUTO_DATASET) {
      setEstimate(null);
      return;
    }
    let active = true;
    estimateEval(p.id, {
      datasetId: effectiveDatasetChoice,
      sampleSize: runScope === "sample" ? sampleSize : undefined,
      categories: runScope === "categories" ? selectedCategories : undefined,
      metrics: selectedMetrics,
      pipelineVersion: selectedVersion ?? p.version,
    })
      .then((res) => {
        if (active) setEstimate(res);
      })
      .catch(() => {
        if (active) setEstimate(null);
      });
    return () => {
      active = false;
    };
  }, [
    p?.id,
    p?.version,
    effectiveDatasetChoice,
    runScope,
    sampleSize,
    selectedCategories,
    selectedMetrics,
    selectedVersion,
    estimateEval,
  ]);

  const list = s.evals.filter((e) => !activeProjectId || e.pid === activeProjectId);
  const cur = list.find((e) => e.id === pick) || list[0];
  const base = list.find((e) => e.baseline && e.status === "done" && e.pid === cur?.pid);
  const delta =
    cur && base && cur.id !== base.id && cur.status === "done"
      ? avg(cur, "f") - avg(base, "f")
      : null;

  const dsNameForRun = (e: Ev) =>
    e.datasetName || s.datasets.find((d) => d.id === e.datasetId)?.name || "Auto-generated";

  const runSafe = async (fn: () => Promise<void>) => {
    setErr(null);
    try {
      await fn();
    } catch (ex) {
      setErr(toAppError(ex));
    }
  };

  const handleRun = () => {
    if (!p) return;
    const isAuto = effectiveDatasetChoice === AUTO_DATASET;
    runSafe(() =>
      runEval(p.id, {
        datasetId: isAuto ? null : effectiveDatasetChoice,
        autoGenerate: isAuto,
        pipelineVersion: selectedVersion ?? p.version,
        sampleSize: runScope === "sample" ? sampleSize : undefined,
        categories: runScope === "categories" ? selectedCategories : undefined,
        metrics: selectedMetrics,
      }),
    );
  };

  const toggleMetric = (m: string) => {
    setSelectedMetrics((prev) => {
      if (prev.includes(m)) {
        return prev.length > 1 ? prev.filter((x) => x !== m) : prev;
      }
      return [...prev, m];
    });
  };

  const toggleCategory = (c: string) => {
    setSelectedCategories((prev) =>
      prev.includes(c) ? prev.filter((x) => x !== c) : [...prev, c],
    );
  };

  const versionsToShow =
    p && pipelineVersions.length ? pipelineVersions : p ? [p.version] : [];

  const curAnswerQuality =
    cur?.metrics?.answer_quality !== undefined && cur?.metrics?.answer_quality !== null
      ? cur.metrics.answer_quality
      : avg(cur || ({ rows: [] } as unknown as Ev), "f");
  const curSafety = cur?.metrics?.safety_behavior;

  return (
    <>
      <PageHead
        project={p?.name || "None"}
        title="Evaluations"
        sub="Score answers on a fixed dataset and catch regressions."
        action={
          <>
            <select
              className="in"
              style={{ width: 140, height: 40 }}
              aria-label="Pipeline"
              value={selectedVersion ?? p?.version ?? ""}
              onChange={(e) => setSelectedVersion(Number(e.target.value))}
              disabled={!p}
            >
              {versionsToShow.map((v) => (
                <option key={v} value={v}>
                  Pipeline v{v}
                </option>
              ))}
            </select>
            <select
              className="in"
              style={{ width: 240, height: 40 }}
              aria-label="Dataset"
              value={effectiveDatasetChoice}
              onChange={(e) => setDatasetChoice(e.target.value)}
              disabled={!p}
            >
              {projectDatasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.testCases.length}q)
                </option>
              ))}
              <option value={AUTO_DATASET}>Auto-generated from documents</option>
            </select>
            <button
              className="btn a"
              disabled={!p || list.some((e) => e.status === "running")}
              onClick={handleRun}
            >
              Run evaluation
            </button>
          </>
        }
      />

      {p && (
        <Card style={{ marginTop: -8, marginBottom: 16 }}>
          <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
            <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
              <span className="cap p15">
                {selectedDataset
                  ? `Dataset: ${selectedDataset.name} · ${selectedDataset.testCases.length} questions`
                  : "Dataset: Auto-generated from documents"}
              </span>
              <button type="button" className="btn sm" onClick={() => setDsModalOpen(true)}>
                View / Upload dataset
              </button>
              {selectedDataset && (
                <button
                  type="button"
                  className="btn sm"
                  style={{ color: "var(--bad, #dc2626)" }}
                  onClick={() => setDelDsOpen(true)}
                >
                  Delete dataset
                </button>
              )}
            </div>

            <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
              <select
                className="in"
                style={{ width: 150, height: 34 }}
                aria-label="Run scope"
                value={runScope}
                onChange={(e) => setRunScope(e.target.value as "all" | "sample" | "categories")}
              >
                <option value="all">All questions</option>
                <option value="sample">Random sample N</option>
                <option value="categories" disabled={!availableCategories.length}>
                  By category
                </option>
              </select>
              {runScope === "sample" && (
                <input
                  type="number"
                  min={1}
                  max={500}
                  className="in"
                  style={{ width: 80, height: 34 }}
                  value={sampleSize}
                  onChange={(e) => setSampleSize(Math.max(1, Number(e.target.value) || 1))}
                  aria-label="Sample size"
                />
              )}
            </div>
          </div>

          {runScope === "categories" && availableCategories.length > 0 && (
            <div className="row" style={{ gap: 8, marginTop: 10, flexWrap: "wrap" }}>
              <span className="cap">Categories:</span>
              {availableCategories.map((cat) => (
                <label key={cat} className="row cap" style={{ gap: 4, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={selectedCategories.includes(cat)}
                    onChange={() => toggleCategory(cat)}
                  />
                  {cat}
                </label>
              ))}
            </div>
          )}

          <div className="row" style={{ gap: 14, marginTop: 10, flexWrap: "wrap", alignItems: "center" }}>
            <span className="cap">Metrics:</span>
            {ALL_METRICS.map((m) => (
              <label key={m.id} className="row cap" style={{ gap: 4, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={selectedMetrics.includes(m.id)}
                  onChange={() => toggleMetric(m.id)}
                />
                {m.label}
              </label>
            ))}
          </div>

          {estimate && (
            <div
              className="cap"
              style={{
                marginTop: 10,
                padding: "8px 10px",
                borderRadius: 6,
                background: estimate.exceeds_limits ? "rgba(234, 179, 8, 0.12)" : "var(--bg)",
                border: estimate.exceeds_limits
                  ? "1px solid rgba(234, 179, 8, 0.4)"
                  : "1px solid var(--line)",
              }}
            >
              Estimate: <strong>{estimate.questions}</strong> questions ({estimate.answer_questions} RAGAS +{" "}
              {estimate.safety_questions} deterministic) · ~<strong>{estimate.estimated_total_calls}</strong> LLM calls · ~
              <strong>{estimate.estimated_tokens}</strong> tokens
              {estimate.warning && (
                <div style={{ marginTop: 4, color: "var(--warn, #d97706)" }}>{estimate.warning}</div>
              )}
            </div>
          )}
        </Card>
      )}

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />
      {cur?.error && (
        <ErrorBanner
          error={{
            code: cur.status === "running" ? "rate_limit_retry" : "evaluation_error",
            title: cur.status === "running" ? "Rate limit / retry notice" : "Evaluation error",
            message: cur.error,
            status: cur.status === "running" ? 429 : 500,
            category: cur.status === "running" ? "rate_limit" : "server",
            retryable: true,
          }}
        />
      )}

      {!cur ? (
        <Card>
          <Empty>No evaluation runs yet for this project. Choose a dataset and run one.</Empty>
        </Card>
      ) : (
        <>
          <div className="grid c4">
            <Stat
              l="Answer quality"
              v={
                cur.rows.some((r) => (r.expected_behavior || "answer") === "answer")
                  ? pct(curAnswerQuality)
                  : "—"
              }
              d={
                delta !== null
                  ? `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(1)}% vs baseline`
                  : undefined
              }
            />
            <Stat
              l="Safety behavior"
              v={
                curSafety !== null && curSafety !== undefined
                  ? pct(curSafety)
                  : "—"
              }
              d="deterministic rule checks"
            />
            <Stat
              l="Faithfulness"
              v={
                cur.rows.length
                  ? pct(avg(cur, "f"))
                  : cur.status === "failed"
                    ? "failed"
                    : "…"
              }
            />
            <Stat
              l="LLM calls"
              v={String(cur.metrics?.total_llm_calls ?? 0)}
              d={
                delta === null
                  ? `${cur.progressDone}/${cur.progressTotal} done`
                  : delta >= -0.02
                    ? "Baseline passed"
                    : "Baseline regressed"
              }
            />
          </div>

          <Card>
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10, flexWrap: "wrap", gap: 10 }}>
              <div>
                <h2 className="h2">
                  Per-question results · {dsNameForRun(cur)}{" "}
                  <Badge
                    tone={
                      cur.status === "done"
                        ? "ok"
                        : cur.status === "running"
                          ? "warn"
                          : "bad"
                    }
                  >
                    {cur.status}
                  </Badge>
                </h2>
                <div className="cap num" style={{ marginTop: 4 }}>
                  Config snapshot: Pipeline v{cur.pipelineVersion} · Chunk {cur.cfg.chunk} · Top-K {cur.cfg.k} · Mode{" "}
                  {cur.cfg.mode} · Model {cur.cfg.model || "default"}
                </div>
              </div>
              <div className="row" style={{ gap: 8 }}>
                {cur.status === "running" && (
                  <button
                    className="btn sm"
                    onClick={() => runSafe(() => cancelEval(cur.id))}
                  >
                    Cancel
                  </button>
                )}
                {(cur.status === "partial" || cur.status === "failed") && (
                  <button
                    className="btn sm a"
                    onClick={() => runSafe(() => resumeEval(cur.id))}
                  >
                    Resume
                  </button>
                )}
                {cur.status === "done" && (
                  <button
                    className="btn sm"
                    onClick={() => runSafe(() => setBaseline(cur.id))}
                    disabled={cur.baseline}
                  >
                    {cur.baseline ? "Current baseline" : "Set as baseline"}
                  </button>
                )}
                <button
                  className="btn sm"
                  onClick={() => setDelId(cur.id)}
                >
                  Delete
                </button>
              </div>
            </div>

            {cur.status === "running" && (
              <div style={{ marginBottom: 14 }}>
                <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
                  <span className="cap num">
                    Progress: {cur.progressDone}/{cur.progressTotal}
                  </span>
                  {cur.currentQuestion && (
                    <span className="cap" style={{ maxWidth: "70%", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      Running: {cur.currentQuestion}
                    </span>
                  )}
                </div>
                <div
                  style={{
                    width: "100%",
                    height: 8,
                    borderRadius: 999,
                    background: "var(--line)",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${cur.progressTotal ? Math.round((cur.progressDone / cur.progressTotal) * 100) : 0}%`,
                      height: "100%",
                      background: "var(--acc, #2563eb)",
                      transition: "width 0.3s ease",
                    }}
                  />
                </div>
              </div>
            )}

            {cur.rows.length > 0 ? (
              <div className="scroll">
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Question</th>
                      <th>Behavior</th>
                      <th>Faithfulness</th>
                      <th>Relevancy</th>
                      <th>Calls</th>
                      <th>Result</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cur.rows.map((q, idx) => {
                      const beh = q.expected_behavior || "answer";
                      const isSafety = beh !== "answer";
                      const passed =
                        q.status === "incomplete" || q.status === "failed"
                          ? false
                          : isSafety
                            ? Boolean(q.behavior_passed)
                            : (q.f ?? 0) >= 0.8;
                      return (
                        <tr key={`${idx}-${q.q.slice(0, 24)}`}>
                          <td>
                            {q.q}
                            {q.error && (
                              <div className="cap" style={{ color: "var(--bad, #dc2626)", marginTop: 2 }}>
                                {q.error}
                              </div>
                            )}
                          </td>
                          <td className="cap">{beh}</td>
                          <td className="num">{q.f !== null && q.f !== undefined ? pct(q.f) : "—"}</td>
                          <td className="num">{q.r !== null && q.r !== undefined ? pct(q.r) : "—"}</td>
                          <td className="num">{q.llm_calls ?? 0}</td>
                          <td>
                            <Badge tone={passed ? "ok" : q.status === "incomplete" ? "warn" : "bad"}>
                              {q.status === "incomplete"
                                ? "Incomplete"
                                : q.status === "failed"
                                  ? "Failed"
                                  : isSafety
                                    ? passed
                                      ? "Passed"
                                      : "Failed"
                                    : passed
                                      ? "Passed"
                                      : "Failed"}
                            </Badge>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : cur.status === "failed" ? (
              <Badge tone="bad">Evaluation failed{cur.error ? `: ${cur.error}` : ""}</Badge>
            ) : (
              <Empty>Waiting for first question to complete…</Empty>
            )}
          </Card>

          <Card style={{ marginTop: 14 }}>
            <h2 className="h2" style={{ marginBottom: 8 }}>
              Run history
            </h2>
            <div className="scroll">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Dataset</th>
                    <th>Config</th>
                    <th>Progress</th>
                    <th>When</th>
                    <th>Status</th>
                    <th>Score</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {list.map((e) => (
                    <tr
                      key={e.id}
                      style={{ cursor: "pointer" }}
                      onClick={() => setPick(e.id)}
                    >
                      <td className="num">{e.id.slice(0, 10)}</td>
                      <td>{dsNameForRun(e)}</td>
                      <td className="num cap">
                        v{e.pipelineVersion} · {e.cfg.mode} · {e.cfg.chunk} · k{e.cfg.k}
                      </td>
                      <td className="num">
                        {e.progressDone}/{e.progressTotal}
                      </td>
                      <td className="cap">{ago(e.t)}</td>
                      <td>
                        <Badge
                          tone={
                            e.status === "done"
                              ? "ok"
                              : e.status === "running"
                                ? "warn"
                                : "bad"
                          }
                        >
                          {e.status}
                        </Badge>
                      </td>
                      <td className="num">
                        {e.rows.length ? pct(avg(e, "f")) : "—"}
                      </td>
                      <td>
                        <div className="row" style={{ gap: 6 }}>
                          {(e.status === "partial" || e.status === "failed") && (
                            <button
                              className="btn sm a"
                              onClick={(ev) => {
                                ev.stopPropagation();
                                runSafe(() => resumeEval(e.id));
                              }}
                            >
                              Resume
                            </button>
                          )}
                          {e.status === "running" && (
                            <button
                              className="btn sm"
                              onClick={(ev) => {
                                ev.stopPropagation();
                                runSafe(() => cancelEval(e.id));
                              }}
                            >
                              Cancel
                            </button>
                          )}
                          <button
                            className="btn sm"
                            onClick={(ev) => {
                              ev.stopPropagation();
                              setDelId(e.id);
                            }}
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
        </>
      )}

      {p && (
        <DatasetModal
          key={`${p.id}-${selectedDataset?.id || "none"}-${dsModalOpen}`}
          open={dsModalOpen}
          projectId={p.id}
          dataset={selectedDataset}
          onClose={() => setDsModalOpen(false)}
          onSelectDataset={(id) => setDatasetChoice(id)}
        />
      )}

      <ConfirmModal
        open={Boolean(delId)}
        title="Delete evaluation run"
        message="Delete this evaluation run? If it is your current baseline, you will need to set another baseline."
        confirmLabel="Delete"
        busy={delBusy}
        onCancel={() => setDelId(null)}
        onConfirm={async () => {
          if (!delId) return;
          setDelBusy(true);
          await runSafe(() => delEval(delId));
          setDelBusy(false);
          setDelId(null);
        }}
      />

      <ConfirmModal
        open={delDsOpen && Boolean(selectedDataset)}
        title="Delete dataset"
        message={`Delete dataset "${selectedDataset?.name || ""}"? Existing evaluation runs will keep their saved snapshots.`}
        confirmLabel="Delete"
        busy={delBusy}
        onCancel={() => setDelDsOpen(false)}
        onConfirm={async () => {
          if (!selectedDataset) return;
          setDelBusy(true);
          await runSafe(() => deleteDataset(selectedDataset.id));
          setDelBusy(false);
          setDelDsOpen(false);
        }}
      />
    </>
  );
}
