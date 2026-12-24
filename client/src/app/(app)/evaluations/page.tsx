"use client";
import Link from "next/link";
import { Fragment, useEffect, useState } from "react";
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
  { id: "key_fact_recall", label: "Key fact recall" },
  { id: "context_precision", label: "Context precision (opt-in)" },
  { id: "context_recall", label: "Context recall (opt-in)" },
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
    retryIncompleteEval,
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
    "key_fact_recall",
  ]);
  const [includeRuleFaithfulness, setIncludeRuleFaithfulness] = useState<boolean>(false);
  const [expandedRow, setExpandedRow] = useState<number | null>(null);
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
  const availableCategories = (() => {
    if (!selectedDataset) return [];
    const cats = new Set<string>();
    for (const tc of selectedDataset.testCases) {
      if (tc.category) cats.add(tc.category);
    }
    return Array.from(cats).sort();
  })();

  const displayedEstimate =
    !p?.id || effectiveDatasetChoice === AUTO_DATASET ? null : estimate;

  useEffect(() => {
    if (!p?.id || effectiveDatasetChoice === AUTO_DATASET) {
      return;
    }
    let active = true;
    estimateEval(p.id, {
      datasetId: effectiveDatasetChoice,
      sampleSize: runScope === "sample" ? sampleSize : undefined,
      categories: runScope === "categories" ? selectedCategories : undefined,
      metrics: selectedMetrics,
      pipelineVersion: selectedVersion ?? p.version,
      includeRuleFaithfulness,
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
    includeRuleFaithfulness,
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
        includeRuleFaithfulness,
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

  const hasIncompleteRows = (e: Ev) =>
    e.rows.some(
      (r) =>
        r.status === "incomplete" ||
        r.status === "failed" ||
        Boolean(r.metric_errors && Object.keys(r.metric_errors).length > 0) ||
        Boolean(r.llm_errors && r.llm_errors.length > 0) ||
        ((r.expected_behavior || "answer") === "answer" && Boolean(r.error)),
    );

  const baselineMismatchReasons = (() => {
    if (!cur || !base || cur.id === base.id) return [];
    const diffs: string[] = [];
    const curActualModels = cur.metrics?.actual_models?.length
      ? cur.metrics.actual_models
      : [cur.cfg.model || "default"];
    const baseActualModels = base.metrics?.actual_models?.length
      ? base.metrics.actual_models
      : [base.cfg.model || "default"];
    if (curActualModels.join(", ") !== baseActualModels.join(", ")) {
      diffs.push(`Model (${baseActualModels.join(", ")} vs ${curActualModels.join(", ")})`);
    }
    const curJudgeModels = cur.metrics?.actual_judge_models || [];
    const baseJudgeModels = base.metrics?.actual_judge_models || [];
    if (
      curJudgeModels.length > 0 &&
      baseJudgeModels.length > 0 &&
      curJudgeModels.join(", ") !== baseJudgeModels.join(", ")
    ) {
      diffs.push(`Judge (${baseJudgeModels.join(", ")} vs ${curJudgeModels.join(", ")})`);
    }
    if (cur.cfg.k !== base.cfg.k) {
      diffs.push(`Top-K (${base.cfg.k} vs ${cur.cfg.k})`);
    }
    if (cur.cfg.mode !== base.cfg.mode) {
      diffs.push(`Mode (${base.cfg.mode} vs ${cur.cfg.mode})`);
    }
    if (cur.cfg.chunk !== base.cfg.chunk) {
      diffs.push(`Chunk (${base.cfg.chunk} vs ${cur.cfg.chunk})`);
    }
    return diffs;
  })();

  const fallbackRowCount = cur
    ? cur.rows.filter(
        (r) =>
          Boolean(r.fallback_used) ||
          (Boolean(r.actual_model) && Boolean(cur.cfg.model) && r.actual_model !== cur.cfg.model),
      ).length
    : 0;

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
            <label className="row cap" style={{ gap: 4, cursor: "pointer", marginLeft: 8 }}>
              <input
                type="checkbox"
                checked={includeRuleFaithfulness}
                onChange={(e) => setIncludeRuleFaithfulness(e.target.checked)}
              />
              Include informational faithfulness for rule rows
            </label>
          </div>

          {displayedEstimate && (
            <div
              className="cap"
              style={{
                marginTop: 10,
                padding: "8px 10px",
                borderRadius: 6,
                background: displayedEstimate.exceeds_limits ? "rgba(234, 179, 8, 0.12)" : "var(--bg)",
                border: displayedEstimate.exceeds_limits
                  ? "1px solid rgba(234, 179, 8, 0.4)"
                  : "1px solid var(--line)",
              }}
            >
              Estimate: <strong>{displayedEstimate.questions}</strong> questions ({displayedEstimate.answer_questions} RAGAS +{" "}
              {displayedEstimate.safety_questions} deterministic) · ~<strong>{displayedEstimate.estimated_total_calls}</strong> LLM calls · ~
              <strong>{displayedEstimate.estimated_tokens}</strong> tokens
              {displayedEstimate.warning && (
                <div style={{ marginTop: 4, color: "var(--warn, #d97706)" }}>{displayedEstimate.warning}</div>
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
              l="Refusal rate"
              v={
                cur.metrics?.refusal_rate !== null && cur.metrics?.refusal_rate !== undefined
                  ? pct(cur.metrics.refusal_rate)
                  : "—"
              }
              d={
                curSafety !== null && curSafety !== undefined
                  ? `Safety: ${pct(curSafety)}`
                  : `${cur.metrics?.retrieval_failure_count ?? 0} retrieval failures`
              }
            />
            <Stat
              l="Faithfulness"
              v={
                cur.metrics?.faithfulness !== null && cur.metrics?.faithfulness !== undefined
                  ? pct(cur.metrics.faithfulness)
                  : cur.rows.length
                    ? "error"
                    : cur.status === "failed"
                      ? "failed"
                      : "…"
              }
              d={
                cur.metrics?.incomplete_count
                  ? `${cur.metrics.incomplete_count} incomplete`
                  : undefined
              }
            />
            <Stat
              l="LLM calls"
              v={String(cur.metrics?.total_llm_calls ?? 0)}
              d={
                cur.metrics?.call_breakdown && Object.keys(cur.metrics.call_breakdown).length > 0
                  ? Object.entries(cur.metrics.call_breakdown)
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(" · ")
                  : delta === null
                    ? `${cur.progressDone}/${cur.progressTotal} done`
                    : delta >= -0.02
                      ? "Baseline passed"
                      : "Baseline regressed"
              }
            />
          </div>

          {cur.rows.some((r) => r.retrieval_failure) && (
            <Card style={{ marginBottom: 14, borderColor: "rgba(220, 38, 38, 0.4)" }}>
              <h2 className="h2" style={{ marginBottom: 8, color: "var(--bad, #dc2626)" }}>
                Failures to inspect ({cur.rows.filter((r) => r.retrieval_failure).length})
              </h2>
              <div className="scroll">
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Question</th>
                      <th>Answer</th>
                      <th>Retrieved chunks</th>
                      <th>Expected source chunks</th>
                      <th>Trace</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cur.rows
                      .filter((r) => r.retrieval_failure)
                      .map((r, i) => (
                        <tr key={`rf-${i}`}>
                          <td>{r.q}</td>
                          <td className="cap">{r.answer || "—"}</td>
                          <td className="num cap">
                            {r.retrieved_chunk_ids?.length
                              ? r.retrieved_chunk_ids.join(", ")
                              : "none"}
                          </td>
                          <td className="num cap">
                            {r.expected_chunk_ids?.length
                              ? r.expected_chunk_ids.join(", ")
                              : "none"}
                          </td>
                          <td>
                            {r.trace_id ? (
                              <Link className="btn sm" href={`/traces/${r.trace_id}`}>
                                View trace
                              </Link>
                            ) : (
                              "—"
                            )}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          <Card>
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 10, flexWrap: "wrap", gap: 10 }}>
              <div>
                <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                  <h2 className="h2">
                    Per-question results · {dsNameForRun(cur)}
                  </h2>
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
                  <Badge tone="ok">Model: {cur.cfg.model || "default"}</Badge>
                  {cur.metrics?.actual_models && cur.metrics.actual_models.length > 0 && (
                    <Badge tone="ok">
                      Actual: {cur.metrics.actual_models.join(", ")}
                    </Badge>
                  )}
                  {cur.metrics?.actual_judge_models && cur.metrics.actual_judge_models.length > 0 && (
                    <Badge tone="ok">
                      Judge: {cur.metrics.actual_judge_models.join(", ")}
                    </Badge>
                  )}
                  <Badge tone="ok">Top-K: {cur.cfg.k}</Badge>
                </div>
                <div className="cap num" style={{ marginTop: 4 }}>
                  Pipeline v{cur.pipelineVersion} · Chunk {cur.cfg.chunk} · Mode {cur.cfg.mode}
                </div>
                {fallbackRowCount > 0 && (
                  <div
                    className="cap"
                    style={{
                      marginTop: 8,
                      padding: "6px 10px",
                      borderRadius: 6,
                      background: "rgba(234, 179, 8, 0.12)",
                      border: "1px solid rgba(234, 179, 8, 0.45)",
                      color: "var(--warn, #b45309)",
                    }}
                  >
                    Warning: {fallbackRowCount} of {cur.rows.length} rows used the fallback model
                  </div>
                )}
                {(baselineMismatchReasons.length > 0 || cur.baselineComparisonWarning) && (
                  <div
                    className="cap"
                    style={{
                      marginTop: 8,
                      padding: "6px 10px",
                      borderRadius: 6,
                      background: "rgba(234, 179, 8, 0.12)",
                      border: "1px solid rgba(234, 179, 8, 0.45)",
                      color: "var(--warn, #b45309)",
                    }}
                  >
                    Warning: Comparing against baseline run with different config —{" "}
                    {baselineMismatchReasons.length > 0
                      ? baselineMismatchReasons.join(", ")
                      : cur.baselineComparisonWarning}
                  </div>
                )}
              </div>
              <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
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
                {cur.status !== "running" && hasIncompleteRows(cur) && (
                  <button
                    className="btn sm a"
                    onClick={() => runSafe(() => retryIncompleteEval(cur.id))}
                  >
                    Retry incomplete rows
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
                      <th>Answer</th>
                      <th>Faithfulness</th>
                      <th>Relevancy</th>
                      <th>Key facts</th>
                      <th>Calls</th>
                      <th>Result</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {cur.rows.map((q, idx) => {
                      const beh = q.expected_behavior || "answer";
                      const isSafety = beh !== "answer";
                      const hasMetricError =
                        Boolean(q.metric_errors && Object.keys(q.metric_errors).length > 0);
                      const passed =
                        q.status === "incomplete" || q.status === "failed"
                          ? false
                          : q.passed !== null && q.passed !== undefined
                            ? q.passed
                            : isSafety
                              ? Boolean(q.behavior_passed)
                              : (q.f ?? 0) >= 0.8 &&
                                (q.r ?? 0) >= 0.5 &&
                                !q.is_refusal &&
                                q.key_facts_passed !== false;
                      const isOpen = expandedRow === idx;
                      const renderMetric = (val: number | null | undefined, key: string) => {
                        if (val !== null && val !== undefined) return pct(val);
                        if (q.metric_errors?.[key] || (!isSafety && q.error)) {
                          return (
                            <span style={{ color: "var(--bad, #dc2626)", fontWeight: 600 }}>
                              error
                            </span>
                          );
                        }
                        return "—";
                      };
                      return (
                        <Fragment key={`${idx}-${q.q.slice(0, 24)}`}>
                          <tr
                            style={{ cursor: "pointer" }}
                            onClick={() => setExpandedRow(isOpen ? null : idx)}
                          >
                            <td>
                              {q.q}
                              {q.error && (
                                <div className="cap" style={{ color: "var(--bad, #dc2626)", marginTop: 2 }}>
                                  {q.error}
                                </div>
                              )}
                            </td>
                            <td
                              className="cap"
                              style={{
                                maxWidth: 260,
                                overflow: "hidden",
                                textOverflow: "ellipsis",
                                whiteSpace: "nowrap",
                              }}
                              title={q.answer || ""}
                            >
                              {q.answer || "—"}
                            </td>
                            <td className="num" title={q.faithfulness_note || undefined}>
                              {renderMetric(q.f, "faithfulness")}
                              {q.faithfulness_note && q.f !== null && q.f !== undefined && (
                                <div className="cap" style={{ fontSize: 11, opacity: 0.8 }}>
                                  info only
                                </div>
                              )}
                            </td>
                            <td className="num">{renderMetric(q.r, "answer_relevancy")}</td>
                            <td className="num">
                              {beh === "refuse" ||
                              beh === "block" ||
                              beh === "mask_pii" ||
                              beh === "grounding_trap"
                                ? "n/a"
                                : q.kfr !== null && q.kfr !== undefined
                                  ? pct(q.kfr)
                                  : beh === "correct_premise"
                                    ? "n/a"
                                    : "—"}
                            </td>
                            <td className="num" title={q.call_breakdown ? JSON.stringify(q.call_breakdown) : ""}>
                              {q.llm_calls ?? 0}
                            </td>
                            <td>
                              <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                                <Badge
                                  tone={
                                    q.status === "incomplete" || hasMetricError
                                      ? "warn"
                                      : passed
                                        ? "ok"
                                        : "bad"
                                  }
                                >
                                  {q.status === "incomplete"
                                    ? "Incomplete"
                                    : q.status === "failed"
                                      ? "Failed"
                                      : hasMetricError && !passed
                                        ? "Incomplete"
                                        : passed
                                          ? "Passed"
                                          : "Failed"}
                                </Badge>
                                {(q.fallback_used ||
                                  (q.actual_model &&
                                    cur.cfg.model &&
                                    q.actual_model !== cur.cfg.model)) && (
                                  <Badge tone="warn">fallback</Badge>
                                )}
                              </div>
                            </td>
                            <td>
                              <button
                                type="button"
                                className="btn sm"
                                onClick={(ev) => {
                                  ev.stopPropagation();
                                  setExpandedRow(isOpen ? null : idx);
                                }}
                              >
                                {isOpen ? "Hide" : "View"}
                              </button>
                            </td>
                          </tr>
                          {isOpen && (
                            <tr>
                              <td colSpan={8} style={{ background: "var(--bg)", padding: 12 }}>
                                <div style={{ display: "grid", gap: 10 }}>
                                  <div>
                                    <strong>Answer:</strong>
                                    <div style={{ marginTop: 4, whiteSpace: "pre-wrap" }}>
                                      {q.answer || "(empty)"}
                                    </div>
                                  </div>
                                  <div className="row cap" style={{ gap: 14, flexWrap: "wrap" }}>
                                    <span>Behavior: {beh}</span>
                                    <span>Refusal: {q.is_refusal ? "Yes" : "No"}</span>
                                    {q.actual_model && (
                                      <span>
                                        Pipeline model: {q.actual_provider ? `${q.actual_provider}/` : ""}
                                        {q.actual_model}
                                      </span>
                                    )}
                                    {q.judge_models && q.judge_models.length > 0 && (
                                      <span>Judge model(s): {q.judge_models.join(", ")}</span>
                                    )}
                                    {q.trace_id && (
                                      <Link className="btn sm" href={`/traces/${q.trace_id}`}>
                                        Open trace
                                      </Link>
                                    )}
                                  </div>
                                  {q.faithfulness_note && (
                                    <div className="cap" style={{ color: "var(--warn, #b45309)" }}>
                                      <strong>Note:</strong> {q.faithfulness_note}
                                    </div>
                                  )}
                                  {q.llm_errors && q.llm_errors.length > 0 && (
                                    <div>
                                      <strong className="cap" style={{ color: "var(--bad, #dc2626)" }}>
                                        LLM Provider Errors ({q.llm_errors.length}):
                                      </strong>
                                      <div style={{ display: "grid", gap: 6, marginTop: 4 }}>
                                        {q.llm_errors.map((le, lei) => (
                                          <div
                                            key={`le-${idx}-${lei}`}
                                            className="cap num"
                                            style={{
                                              padding: "6px 8px",
                                              borderRadius: 6,
                                              border: "1px solid rgba(220, 38, 38, 0.35)",
                                              background: "rgba(220, 38, 38, 0.06)",
                                            }}
                                          >
                                            <strong>{le.metric || "llm"}</strong> ({le.provider || "unknown"}
                                            {le.status_code !== null && le.status_code !== undefined
                                              ? ` · HTTP ${le.status_code}`
                                              : ""}
                                            {le.retry_after !== null && le.retry_after !== undefined
                                              ? ` · retry-after ${le.retry_after}s`
                                              : ""}
                                            ): {le.raw_message}
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                  {q.call_breakdown && Object.keys(q.call_breakdown).length > 0 && (
                                    <div className="cap num">
                                      <strong>Call breakdown:</strong>{" "}
                                      {Object.entries(q.call_breakdown)
                                        .map(([k, v]) => `${k}: ${v}`)
                                        .join(" · ")}
                                    </div>
                                  )}
                                  {q.call_logs && q.call_logs.length > 0 && (
                                    <div>
                                      <strong className="cap">LLM Call Logs ({q.call_logs.length}):</strong>
                                      <table className="tbl" style={{ marginTop: 6 }}>
                                        <thead>
                                          <tr>
                                            <th>Metric</th>
                                            <th>Provider</th>
                                            <th>Model</th>
                                            <th>Attempt</th>
                                            <th>Status</th>
                                            <th>Tokens (P/C)</th>
                                            <th>Latency</th>
                                            <th>Error / Raw output</th>
                                          </tr>
                                        </thead>
                                        <tbody>
                                          {q.call_logs.map((log, li) => (
                                            <tr key={`log-${idx}-${li}`}>
                                              <td className="cap">{log.metric}</td>
                                              <td className="cap">{log.provider || "—"}</td>
                                              <td className="num cap">{log.model || "—"}</td>
                                              <td className="num">{log.attempt ?? 1}</td>
                                              <td className="num cap">
                                                {log.status_code ?? log.status ?? "ok"}
                                                {log.retry_after !== null && log.retry_after !== undefined
                                                  ? ` (retry ${log.retry_after}s)`
                                                  : ""}
                                              </td>
                                              <td className="num">
                                                {log.prompt_tokens}/{log.completion_tokens}
                                              </td>
                                              <td className="num">{log.latency_ms}ms</td>
                                              <td
                                                className="cap"
                                                style={{
                                                  maxWidth: 320,
                                                  overflow: "hidden",
                                                  textOverflow: "ellipsis",
                                                  whiteSpace: "nowrap",
                                                  color: log.error ? "var(--bad, #dc2626)" : undefined,
                                                }}
                                                title={log.error || log.raw_output}
                                              >
                                                {log.error || log.raw_output || "—"}
                                              </td>
                                            </tr>
                                          ))}
                                        </tbody>
                                      </table>
                                    </div>
                                  )}
                                  {q.pii_detections && q.pii_detections.length > 0 && (
                                    <div>
                                      <strong className="cap">
                                        PII Masking Detections ({q.pii_detections.length}):
                                      </strong>
                                      <table className="tbl" style={{ marginTop: 6 }}>
                                        <thead>
                                          <tr>
                                            <th>Source</th>
                                            <th>Entity type</th>
                                            <th>Span</th>
                                            <th>Score</th>
                                            <th>Recognizer</th>
                                            <th>Masked text</th>
                                          </tr>
                                        </thead>
                                        <tbody>
                                          {q.pii_detections.map((det, di) => (
                                            <tr key={`pii-${idx}-${di}`}>
                                              <td className="cap">{det.source || "—"}</td>
                                              <td className="num">{det.entity_type}</td>
                                              <td className="num">
                                                {det.start}–{det.end}
                                              </td>
                                              <td className="num">{det.score.toFixed(2)}</td>
                                              <td className="cap">{det.recognizer_name || "—"}</td>
                                              <td
                                                className="cap"
                                                style={{
                                                  maxWidth: 280,
                                                  overflow: "hidden",
                                                  textOverflow: "ellipsis",
                                                  whiteSpace: "nowrap",
                                                }}
                                                title={det.masked_text || ""}
                                              >
                                                {det.masked_text || "—"}
                                              </td>
                                            </tr>
                                          ))}
                                        </tbody>
                                      </table>
                                    </div>
                                  )}
                                </div>
                              </td>
                            </tr>
                          )}
                        </Fragment>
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
