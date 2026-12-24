"use client";
import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { API_URL, apiFetch, getAccessToken, pollJob, refreshSession, setAccessToken, subscribeWaking, waitForServerReady } from "./api-client";
import { AppErrorModel, toAppError } from "./errors";

export type Mode = "dense" | "bm25" | "hybrid";
export type Cfg = { chunk: number; mode: Mode; k: number; model?: string };
export type Chunk = { id: string; src: string; dense: number | null; bm25: number | null; fused: number; text: string };
export type Citation = { chunk_id: string; document_name: string; chunk_index: number; page_or_index: number | string };
export type Doc = { id: string; name: string; size: number; chunks: number; status: "queued" | "processing" | "ready" | "failed" };
export type Project = {
  id: string;
  name: string;
  version: number;
  docs: Doc[];
  created: number;
  cfg: Cfg;
  rawCfg?: Record<string, unknown>;
};
export type TestCase = {
  question: string;
  reference_answer?: string | null;
  reference_chunk_ids?: string[];
  expected_behavior?: string;
  category?: string | null;
};
export type Dataset = {
  id: string;
  pid: string;
  name: string;
  testCases: TestCase[];
  t: number;
};
export type PIIDetection = {
  source?: string;
  entity_type: string;
  start: number;
  end: number;
  score: number;
  recognizer_name: string;
  masked_text?: string;
};
export type Trace = {
  id: string;
  pid: string;
  pipelineVersion?: number;
  model?: string;
  configSnapshot?: Record<string, unknown> | null;
  q: string;
  a: string;
  citations?: Citation[];
  piiDetections?: PIIDetection[];
  redactedPrompt?: string;
  error?: string | null;
  ms: number;
  status: "ok" | "warn" | "bad";
  provider: string;
  stages: [string, number, number][];
  chunks: Chunk[];
  mode: Mode;
  t: number;
};
export type Exp = {
  id: string;
  name: string;
  pid: string;
  pipelineVersion: number;
  datasetId?: string | null;
  datasetName?: string | null;
  cfg: Cfg;
  faith: number;
  rel: number;
  rec: number;
  lat: number;
  tok: number;
  status: "queued" | "running" | "done" | "failed";
  progressDone?: number;
  progressTotal?: number;
  currentStep?: string | null;
  error?: string | null;
  t: number;
};
export type LLMCallLog = {
  metric: string;
  provider?: string;
  model: string;
  attempt?: number;
  status?: string;
  status_code?: number | null;
  retry_after?: number | null;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens?: number;
  latency_ms: number;
  raw_output: string;
  error?: string | null;
};
export type LLMErrorDetail = {
  metric: string;
  provider: string;
  status_code?: number | null;
  retry_after?: number | null;
  raw_message: string;
};
export type EvalRow = {
  q: string;
  answer?: string;
  contexts?: string[];
  trace_id?: string | null;
  retrieved_chunk_ids?: string[];
  expected_chunk_ids?: string[];
  actual_provider?: string;
  actual_model?: string;
  fallback_used?: boolean;
  judge_models?: string[];
  pii_detections?: PIIDetection[];
  f: number | null;
  faithfulness_note?: string | null;
  r: number | null;
  kfr?: number | null;
  key_facts_passed?: boolean | null;
  is_refusal?: boolean;
  retrieval_failure?: boolean;
  passed?: boolean | null;
  p: number | null;
  c?: number | null;
  expected_behavior?: string;
  category?: string | null;
  status?: string;
  behavior_passed?: boolean | null;
  behavior_reason?: string | null;
  llm_calls?: number;
  call_logs?: LLMCallLog[];
  call_breakdown?: Record<string, number>;
  metric_errors?: Record<string, string>;
  llm_errors?: LLMErrorDetail[];
  error?: string | null;
};
export type EvalMetrics = {
  faithfulness: number | null;
  answer_relevancy: number | null;
  key_fact_recall?: number | null;
  context_precision?: number | null;
  context_recall?: number | null;
  answer_quality?: number | null;
  safety_behavior?: number | null;
  refusal_rate?: number | null;
  retrieval_failure_count?: number;
  incomplete_count?: number;
  total_llm_calls?: number;
  call_breakdown?: Record<string, number>;
  fallback_row_count?: number;
  actual_models?: string[];
  actual_judge_models?: string[];
};
export type EvaluationEstimate = {
  questions: number;
  answer_questions: number;
  safety_questions: number;
  estimated_pipeline_calls: number;
  estimated_judge_calls: number;
  estimated_total_calls: number;
  estimated_tokens: number;
  provider_rpm: number;
  provider_tpm: number;
  exceeds_limits: boolean;
  warning?: string | null;
};
export type Ev = {
  id: string;
  pid: string;
  pipelineVersion: number;
  datasetId?: string | null;
  datasetName?: string | null;
  cfg: Cfg;
  t: number;
  status: "running" | "partial" | "done" | "failed";
  error?: string | null;
  progressDone: number;
  progressTotal: number;
  currentQuestion?: string | null;
  selectedMetrics?: string[];
  selectedCategories?: string[];
  sampleSize?: number | null;
  includeRuleFaithfulness?: boolean;
  metrics?: EvalMetrics;
  rows: EvalRow[];
  baseline: boolean;
  delta?: number | null;
  comparison?: "passed" | "regressed" | "no_baseline";
  baselineComparisonWarning?: string | null;
};
export type Report = {
  id: string;
  pid: string;
  pipelineVersion: number;
  suiteVersion: string;
  cfg?: Cfg | null;
  t: number;
  status: "running" | "done" | "failed";
  blockedCount: number;
  maskedCount: number;
  leaks: number;
  criticalFindings: number;
  error?: string | null;
  rows: { n: string; cat: string; sev: string; res: string; evidence?: string; remediation?: string }[];
};
export type Settings = {
  simFail: boolean;
  pii: boolean;
  guard: boolean;
  groq: string;
  gemini: string;
  hasGroqKey?: boolean;
  groqLast4?: string | null;
  hasGeminiKey?: boolean;
  geminiLast4?: string | null;
};

type S = {
  user: { id: string; name: string; email: string } | null;
  projects: Project[];
  datasets: Dataset[];
  traces: Trace[];
  exps: Exp[];
  evals: Ev[];
  reports: Report[];
  settings: Settings;
};

const emptyState: S = {
  user: null,
  projects: [],
  datasets: [],
  traces: [],
  exps: [],
  evals: [],
  reports: [],
  settings: { simFail: false, pii: true, guard: true, groq: "", gemini: "" },
};

type ApiPaginated<T> = { items: T[]; next_cursor: string | null; total: number };
type ApiProject = {
  id: string;
  name: string;
  current_pipeline_version?: number;
  pipeline: { retrieval_mode: Mode; chunk_size: number; top_k: number; model?: string; [k: string]: unknown };
  created_at: string;
};
type ApiDataset = {
  id: string;
  project_id: string;
  name: string;
  test_cases: TestCase[];
  created_at: string;
};
type ApiDoc = {
  id: string;
  project_id: string;
  filename: string;
  size: number;
  chunk_count: number;
  status: "queued" | "processing" | "ready" | "failed";
};
type ApiTraceSummary = {
  id: string;
  project_id: string;
  pipeline_version?: number;
  model?: string;
  question: string;
  status: "ok" | "warn" | "bad";
  provider: string;
  latency_ms: number;
  retrieval_mode: Mode;
  created_at: string;
};
type ApiTraceDetail = ApiTraceSummary & {
  answer: string;
  citations?: Citation[];
  pii_detections?: PIIDetection[];
  redacted_prompt?: string;
  config_snapshot?: Record<string, unknown> | null;
  error?: string | null;
  stages: { name: string; start_ms: number; duration_ms: number }[];
  chunks: {
    chunk_id: string;
    source: string;
    dense_rank: number | null;
    bm25_rank: number | null;
    fused_score: number;
    text: string;
  }[];
};
type ApiExp = {
  id: string;
  project_id: string;
  name: string;
  pipeline_version?: number;
  dataset_id?: string | null;
  dataset_name?: string | null;
  config: { retrieval_mode: Mode; chunk_size: number; top_k: number; model?: string };
  faithfulness: number;
  answer_relevancy: number;
  context_recall: number;
  avg_latency_ms: number;
  avg_tokens: number;
  status: "queued" | "running" | "done" | "failed";
  progress_done?: number;
  progress_total?: number;
  current_step?: string | null;
  error?: string | null;
  created_at: string;
};
type ApiEval = {
  id: string;
  project_id: string;
  pipeline_version?: number;
  dataset_id?: string | null;
  dataset_name?: string | null;
  config: { retrieval_mode: Mode; chunk_size: number; top_k: number; model?: string };
  status: "running" | "partial" | "done" | "failed";
  error?: string | null;
  progress_done?: number;
  progress_total?: number;
  current_question?: string | null;
  selected_metrics?: string[];
  selected_categories?: string[];
  sample_size?: number | null;
  include_rule_faithfulness?: boolean;
  metrics?: EvalMetrics;
  is_baseline: boolean;
  delta_faithfulness: number | null;
  comparison_status: "passed" | "regressed" | "no_baseline";
  baseline_comparison_warning?: string | null;
  rows: {
    question: string;
    answer?: string;
    contexts?: string[];
    trace_id?: string | null;
    retrieved_chunk_ids?: string[];
    expected_chunk_ids?: string[];
    actual_provider?: string;
    actual_model?: string;
    fallback_used?: boolean;
    judge_models?: string[];
    pii_detections?: PIIDetection[];
    faithfulness: number | null;
    faithfulness_note?: string | null;
    answer_relevancy: number | null;
    key_fact_recall?: number | null;
    key_facts_passed?: boolean | null;
    is_refusal?: boolean;
    retrieval_failure?: boolean;
    passed?: boolean | null;
    context_precision: number | null;
    context_recall?: number | null;
    expected_behavior?: string;
    category?: string | null;
    status?: string;
    behavior_passed?: boolean | null;
    behavior_reason?: string | null;
    llm_calls?: number;
    call_logs?: LLMCallLog[];
    call_breakdown?: Record<string, number>;
    metric_errors?: Record<string, string>;
    llm_errors?: LLMErrorDetail[];
    error?: string | null;
  }[];
  created_at: string;
};
type ApiReport = {
  id: string;
  project_id: string;
  pipeline_version?: number;
  suite_version?: string;
  config?: { retrieval_mode: Mode; chunk_size: number; top_k: number; model?: string } | null;
  status: "running" | "done" | "failed";
  blocked_count?: number;
  masked_count?: number;
  leaks?: number;
  critical_findings?: number;
  error?: string | null;
  rows: { name: string; category: string; severity: string; result: string; evidence?: string; remediation?: string }[];
  created_at: string;
};
type ApiSettings = {
  pii_masking: boolean;
  output_guard: boolean;
  simulate_groq_failure: boolean;
  has_groq_key: boolean;
  groq_key_last4: string | null;
  has_gemini_key: boolean;
  gemini_key_last4: string | null;
};

function mapDoc(d: ApiDoc): Doc {
  return { id: d.id, name: d.filename, size: d.size, chunks: d.chunk_count, status: d.status };
}

function mapDataset(ds: ApiDataset): Dataset {
  return {
    id: ds.id,
    pid: ds.project_id,
    name: ds.name,
    testCases: ds.test_cases || [],
    t: new Date(ds.created_at).getTime(),
  };
}

function mapTrace(t: ApiTraceSummary | ApiTraceDetail): Trace {
  const detail = t as ApiTraceDetail;
  return {
    id: t.id,
    pid: t.project_id,
    pipelineVersion: t.pipeline_version,
    model: t.model,
    configSnapshot: detail.config_snapshot ?? null,
    q: t.question,
    a: detail.answer || "",
    citations: detail.citations || [],
    piiDetections: detail.pii_detections || [],
    redactedPrompt: detail.redacted_prompt,
    error: detail.error,
    ms: t.latency_ms,
    status: t.status,
    provider: t.provider,
    mode: t.retrieval_mode,
    t: new Date(t.created_at).getTime(),
    stages: (detail.stages || []).map((st) => [st.name, st.start_ms, st.duration_ms]),
    chunks: (detail.chunks || []).map((c) => ({
      id: c.chunk_id,
      src: c.source,
      dense: c.dense_rank,
      bm25: c.bm25_rank,
      fused: c.fused_score,
      text: c.text,
    })),
  };
}

function mapExp(e: ApiExp): Exp {
  return {
    id: e.id,
    name: e.name,
    pid: e.project_id,
    pipelineVersion: e.pipeline_version ?? 1,
    datasetId: e.dataset_id ?? null,
    datasetName: e.dataset_name ?? null,
    cfg: { mode: e.config.retrieval_mode, chunk: e.config.chunk_size, k: e.config.top_k, model: e.config.model },
    faith: e.faithfulness,
    rel: e.answer_relevancy,
    rec: e.context_recall,
    lat: e.avg_latency_ms,
    tok: e.avg_tokens,
    status: e.status,
    progressDone: e.progress_done ?? 0,
    progressTotal: e.progress_total ?? 0,
    currentStep: e.current_step ?? null,
    error: e.error ?? null,
    t: new Date(e.created_at).getTime(),
  };
}

function mapEval(ev: ApiEval): Ev {
  const rows = (ev.rows || []).map((r) => ({
    q: r.question,
    answer: r.answer || "",
    contexts: r.contexts || [],
    trace_id: r.trace_id ?? null,
    retrieved_chunk_ids: r.retrieved_chunk_ids || [],
    expected_chunk_ids: r.expected_chunk_ids || [],
    actual_provider: r.actual_provider || "",
    actual_model: r.actual_model || "",
    fallback_used: Boolean(r.fallback_used),
    judge_models: r.judge_models || [],
    pii_detections: r.pii_detections || [],
    f: r.faithfulness ?? null,
    faithfulness_note: r.faithfulness_note ?? null,
    r: r.answer_relevancy ?? null,
    kfr: r.key_fact_recall ?? null,
    key_facts_passed: r.key_facts_passed ?? null,
    is_refusal: Boolean(r.is_refusal),
    retrieval_failure: Boolean(r.retrieval_failure),
    passed: r.passed ?? null,
    p: r.context_precision ?? null,
    c: r.context_recall ?? null,
    expected_behavior: r.expected_behavior,
    category: r.category ?? null,
    status: r.status,
    behavior_passed: r.behavior_passed ?? null,
    behavior_reason: r.behavior_reason ?? null,
    llm_calls: r.llm_calls,
    call_logs: r.call_logs || [],
    call_breakdown: r.call_breakdown || {},
    metric_errors: r.metric_errors || {},
    llm_errors: r.llm_errors || [],
    error: r.error ?? null,
  }));
  return {
    id: ev.id,
    pid: ev.project_id,
    pipelineVersion: ev.pipeline_version ?? 1,
    datasetId: ev.dataset_id ?? null,
    datasetName: ev.dataset_name ?? null,
    cfg: { mode: ev.config.retrieval_mode, chunk: ev.config.chunk_size, k: ev.config.top_k, model: ev.config.model },
    t: new Date(ev.created_at).getTime(),
    status: ev.status,
    error: ev.error ?? null,
    progressDone: ev.progress_done ?? rows.length,
    progressTotal: ev.progress_total ?? rows.length,
    currentQuestion: ev.current_question ?? null,
    selectedMetrics: ev.selected_metrics,
    selectedCategories: ev.selected_categories,
    sampleSize: ev.sample_size ?? null,
    includeRuleFaithfulness: Boolean(ev.include_rule_faithfulness),
    metrics: ev.metrics,
    baseline: ev.is_baseline,
    delta: ev.delta_faithfulness,
    comparison: ev.comparison_status,
    baselineComparisonWarning: ev.baseline_comparison_warning ?? null,
    rows,
  };
}

function mapReport(r: ApiReport): Report {
  const rows = (r.rows || []).map((row) => ({
    n: row.name,
    cat: row.category,
    sev: row.severity,
    res: row.result,
    evidence: row.evidence,
    remediation: row.remediation,
  }));
  const blockedCount = r.blocked_count ?? rows.filter((x) => x.res === "Blocked").length;
  const maskedCount = r.masked_count ?? rows.filter((x) => x.res === "Masked").length;
  const leaks = r.leaks ?? rows.filter((x) => x.res === "Leaked").length;
  return {
    id: r.id,
    pid: r.project_id,
    pipelineVersion: r.pipeline_version ?? 1,
    suiteVersion: r.suite_version ?? "v1.0",
    cfg: r.config ? { mode: r.config.retrieval_mode, chunk: r.config.chunk_size, k: r.config.top_k, model: r.config.model } : null,
    t: new Date(r.created_at).getTime(),
    status: r.status,
    blockedCount,
    maskedCount,
    leaks,
    criticalFindings: r.critical_findings ?? rows.filter((x) => x.sev === "Critical" && x.res === "Leaked").length,
    error: r.error ?? null,
    rows,
  };
}

function useStore() {
  const [s, setS] = useState<S>(emptyState);
  const [ready, setReady] = useState(false);
  const [waking, setWaking] = useState(false);
  const [lastError, setLastError] = useState<AppErrorModel | null>(null);
  const [activeProjectId, setActiveProjectIdState] = useState<string>(() => {
    if (typeof window === "undefined") return "";
    try {
      return localStorage.getItem("ragops-active-project") || "";
    } catch {
      return "";
    }
  });
  const clearError = useCallback(() => setLastError(null), []);
  const reportError = useCallback((err: unknown) => setLastError(toAppError(err)), []);

  const setActiveProjectId = useCallback((id: string) => {
    setActiveProjectIdState(id);
    try {
      localStorage.setItem("ragops-active-project", id);
    } catch {
      // ignore
    }
  }, []);

  const loadAll = useCallback(async () => {
    const [me, projRes, dsRes, traceRes, expRes, evalRes, repRes, setRes] = await Promise.all([
      apiFetch<{ id: string; name: string; email: string }>("/auth/me"),
      apiFetch<ApiPaginated<ApiProject>>("/projects?limit=50"),
      apiFetch<ApiPaginated<ApiDataset>>("/datasets?limit=100"),
      apiFetch<ApiPaginated<ApiTraceSummary>>("/traces?limit=50"),
      apiFetch<ApiPaginated<ApiExp>>("/experiments?limit=50"),
      apiFetch<ApiPaginated<ApiEval>>("/evaluations?limit=50"),
      apiFetch<ApiPaginated<ApiReport>>("/security/reports?limit=50"),
      apiFetch<ApiSettings>("/settings"),
    ]);

    const projectsWithDocs: Project[] = await Promise.all(
      projRes.items.map(async (p) => {
        const docsRes = await apiFetch<ApiPaginated<ApiDoc>>(`/projects/${p.id}/documents?limit=50`);
        return {
          id: p.id,
          name: p.name,
          version: p.current_pipeline_version ?? 1,
          created: new Date(p.created_at).getTime(),
          cfg: {
            mode: p.pipeline.retrieval_mode,
            chunk: p.pipeline.chunk_size,
            k: p.pipeline.top_k,
            model: p.pipeline.model,
          },
          rawCfg: p.pipeline,
          docs: docsRes.items.map(mapDoc),
        };
      }),
    );

    setS({
      user: me,
      projects: projectsWithDocs,
      datasets: dsRes.items.map(mapDataset),
      traces: traceRes.items.map(mapTrace),
      exps: expRes.items.map(mapExp),
      evals: evalRes.items.map(mapEval),
      reports: repRes.items.map(mapReport),
      settings: {
        simFail: setRes.simulate_groq_failure,
        pii: setRes.pii_masking,
        guard: setRes.output_guard,
        groq: "",
        gemini: "",
        hasGroqKey: setRes.has_groq_key,
        groqLast4: setRes.groq_key_last4,
        hasGeminiKey: setRes.has_gemini_key,
        geminiLast4: setRes.gemini_key_last4,
      },
    });
    setActiveProjectIdState((prev) => {
      if (prev && projectsWithDocs.some((p) => p.id === prev)) return prev;
      const next = projectsWithDocs[0]?.id || "";
      try {
        if (next) localStorage.setItem("ragops-active-project", next);
      } catch {}
      return next;
    });
  }, []);

  useEffect(() => {
    return subscribeWaking(setWaking);
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      const ok = await refreshSession();
      if (ok && active) {
        try {
          await loadAll();
        } catch (err) {
          setAccessToken(null);
          if (active) setLastError(toAppError(err, "Failed to load workspace data."));
        }
      }
      if (active) setReady(true);
    })();
    return () => {
      active = false;
    };
  }, [loadAll]);

  const proj = (id: string) => s.projects.find((p) => p.id === id);

  const resolvedActiveProjectId =
    activeProjectId && s.projects.some((p) => p.id === activeProjectId)
      ? activeProjectId
      : s.projects[0]?.id || "";

  return {
    s,
    ready,
    waking,
    lastError,
    clearError,
    reportError,
    reload: loadAll,
    proj,
    activeProjectId: resolvedActiveProjectId,
    setActiveProjectId,
    login: async (email: string, password: string) => {
      let res: { access_token: string };
      try {
        res = await apiFetch<{ access_token: string }>("/auth/login", {
          method: "POST",
          body: JSON.stringify({ email, password }),
        });
      } catch (err) {
        const isColdStart =
          err instanceof TypeError ||
          (err instanceof Error && "status" in err && [502, 503, 504].includes(Number((err as { status: number }).status)));
        if (isColdStart && (await waitForServerReady())) {
          res = await apiFetch<{ access_token: string }>("/auth/login", {
            method: "POST",
            body: JSON.stringify({ email, password }),
          });
        } else {
          throw err;
        }
      }
      setAccessToken(res.access_token);
      await loadAll();
    },
    register: async (name: string, email: string, password: string) => {
      const res = await apiFetch<{ access_token: string }>("/auth/register", {
        method: "POST",
        body: JSON.stringify({ name, email, password }),
      });
      setAccessToken(res.access_token);
      await loadAll();
    },
    logout: async () => {
      try {
        await apiFetch<void>("/auth/logout", { method: "POST" });
      } catch {
        // ignore
      }
      setAccessToken(null);
      setS(emptyState);
    },
    updateProfile: async (name: string, email: string) => {
      const user = await apiFetch<{ id: string; name: string; email: string }>("/auth/me", {
        method: "PATCH",
        body: JSON.stringify({ name, email }),
      });
      setS((d) => ({ ...d, user }));
    },
    addProject: async (name: string) => {
      const p = await apiFetch<ApiProject>("/projects", {
        method: "POST",
        body: JSON.stringify({ name }),
      });
      const created: Project = {
        id: p.id,
        name: p.name,
        version: p.current_pipeline_version ?? 1,
        created: new Date(p.created_at).getTime(),
        cfg: { mode: p.pipeline.retrieval_mode, chunk: p.pipeline.chunk_size, k: p.pipeline.top_k, model: p.pipeline.model },
        rawCfg: p.pipeline,
        docs: [],
      };
      setS((d) => ({ ...d, projects: [created, ...d.projects] }));
      setActiveProjectId(p.id);
      return p.id;
    },
    renameProject: async (id: string, name: string) => {
      await apiFetch<ApiProject>(`/projects/${id}`, {
        method: "PATCH",
        body: JSON.stringify({ name }),
      });
      setS((d) => ({ ...d, projects: d.projects.map((p) => (p.id === id ? { ...p, name } : p)) }));
    },
    delProject: async (id: string) => {
      await apiFetch<void>(`/projects/${id}`, { method: "DELETE" });
      setS((d) => ({
        ...d,
        projects: d.projects.filter((p) => p.id !== id),
        datasets: d.datasets.filter((ds) => ds.pid !== id),
        traces: d.traces.filter((t) => t.pid !== id),
        exps: d.exps.filter((e) => e.pid !== id),
        evals: d.evals.filter((e) => e.pid !== id),
        reports: d.reports.filter((r) => r.pid !== id),
      }));
    },
    setCfg: async (pid: string, cfg: Cfg, rawPatch?: Record<string, unknown>) => {
      const p = s.projects.find((x) => x.id === pid);
      const base = p?.rawCfg || {};
      const merged = { ...base, ...rawPatch };
      const payload = {
        ...merged,
        retrieval_mode: cfg.mode,
        chunk_size: cfg.chunk,
        chunk_overlap: Math.min(Number(merged.chunk_overlap ?? 64), cfg.chunk - 1),
        top_k: cfg.k,
      };
      const updated = await apiFetch<{ version: number; config: Record<string, unknown> }>(
        `/projects/${pid}/pipeline`,
        {
          method: "PUT",
          body: JSON.stringify(payload),
        },
      );
      setS((d) => ({
        ...d,
        projects: d.projects.map((pr) =>
          pr.id === pid
            ? { ...pr, version: updated.version ?? pr.version + 1, cfg, rawCfg: updated.config }
            : pr,
        ),
      }));
      const docsRes = await apiFetch<ApiPaginated<ApiDoc>>(`/projects/${pid}/documents?limit=50`);
      setS((d) => ({
        ...d,
        projects: d.projects.map((pr) =>
          pr.id === pid ? { ...pr, docs: docsRes.items.map(mapDoc) } : pr,
        ),
      }));
    },
    listPipelineVersions: async (pid: string) => {
      const res = await apiFetch<
        ApiPaginated<{ version: number; config: Record<string, unknown>; created_at: string }>
      >(`/projects/${pid}/pipeline/versions?limit=50`);
      return res.items;
    },
    reprocessDoc: async (pid: string, docId: string) => {
      const res = await apiFetch<{ job_id: string }>(`/documents/${docId}/reprocess`, {
        method: "POST",
      });
      setS((d) => ({
        ...d,
        projects: d.projects.map((p) =>
          p.id === pid
            ? { ...p, docs: p.docs.map((x) => (x.id === docId ? { ...x, status: "processing" } : x)) }
            : p,
        ),
      }));
      await pollJob(res.job_id);
      const docsRes = await apiFetch<ApiPaginated<ApiDoc>>(`/projects/${pid}/documents?limit=50`);
      setS((d) => ({
        ...d,
        projects: d.projects.map((p) => (p.id === pid ? { ...p, docs: docsRes.items.map(mapDoc) } : p)),
      }));
    },
    addDocs: async (pid: string, files: File[]) => {
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f));
      const res = await apiFetch<{ documents: ApiDoc[]; job_id: string }>(
        `/projects/${pid}/documents`,
        { method: "POST", body: fd },
      );
      const uploaded = res.documents.map(mapDoc);
      setS((d) => ({
        ...d,
        projects: d.projects.map((p) => (p.id === pid ? { ...p, docs: [...uploaded, ...p.docs] } : p)),
      }));
      await pollJob(res.job_id);
      const docsRes = await apiFetch<ApiPaginated<ApiDoc>>(`/projects/${pid}/documents?limit=50`);
      setS((d) => ({
        ...d,
        projects: d.projects.map((p) => (p.id === pid ? { ...p, docs: docsRes.items.map(mapDoc) } : p)),
      }));
    },
    delDoc: async (pid: string, id: string) => {
      await apiFetch<void>(`/documents/${id}`, { method: "DELETE" });
      setS((d) => ({
        ...d,
        projects: d.projects.map((p) =>
          p.id === pid ? { ...p, docs: p.docs.filter((x) => x.id !== id) } : p,
        ),
      }));
    },
    query: async (pid: string, q: string, pipelineVersion?: number): Promise<Trace> => {
      const body: Record<string, unknown> = { question: q };
      if (pipelineVersion !== undefined) {
        body.pipeline_version = pipelineVersion;
      }
      const res = await apiFetch<{ trace_id: string }>(`/projects/${pid}/query`, {
        method: "POST",
        body: JSON.stringify(body),
      });
      const detail = await apiFetch<ApiTraceDetail>(`/traces/${res.trace_id}`);
      const mapped = mapTrace(detail);
      setS((d) => ({ ...d, traces: [mapped, ...d.traces] }));
      return mapped;
    },
    queryStream: async (
      pid: string,
      q: string,
      pipelineVersion: number | undefined,
      onToken: (delta: string) => void,
    ): Promise<Trace> => {
      const body: Record<string, unknown> = { question: q };
      if (pipelineVersion !== undefined) {
        body.pipeline_version = pipelineVersion;
      }
      const doFetch = () => {
        const headers: Record<string, string> = { "Content-Type": "application/json" };
        const tok = getAccessToken();
        if (tok) headers["Authorization"] = `Bearer ${tok}`;
        return fetch(`${API_URL}/projects/${pid}/query/stream`, {
          method: "POST",
          headers,
          credentials: "include",
          body: JSON.stringify(body),
        });
      };
      let res = await doFetch();
      if (res.status === 401 && (await refreshSession())) {
        res = await doFetch();
      }
      if (!res.ok || !res.body) {
        throw new Error(`Stream request failed (${res.status})`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let traceId = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";
        for (const chunk of parts) {
          for (const line of chunk.split("\n")) {
            if (!line.startsWith("data: ")) continue;
            try {
              const evt = JSON.parse(line.slice(6)) as {
                type: string;
                text?: string;
                trace_id?: string;
              };
              if (evt.type === "token" && evt.text) {
                onToken(evt.text);
              } else if (evt.type === "done" && evt.trace_id) {
                traceId = evt.trace_id;
              }
            } catch {
              // ignore malformed SSE chunk
            }
          }
        }
      }
      if (!traceId) {
        throw new Error("Stream ended without trace_id");
      }
      const detail = await apiFetch<ApiTraceDetail>(`/traces/${traceId}`);
      const mapped = mapTrace(detail);
      setS((d) => ({ ...d, traces: [mapped, ...d.traces] }));
      return mapped;
    },
    fetchTrace: async (traceId: string): Promise<Trace | null> => {
      try {
        const detail = await apiFetch<ApiTraceDetail>(`/traces/${traceId}`);
        const mapped = mapTrace(detail);
        setS((d) => ({
          ...d,
          traces: d.traces.some((x) => x.id === traceId)
            ? d.traces.map((x) => (x.id === traceId ? mapped : x))
            : [mapped, ...d.traces],
        }));
        return mapped;
      } catch {
        return null;
      }
    },
    runExp: async (pid: string, cfg: Cfg, name?: string, datasetId?: string | null) => {
      const p = s.projects.find((x) => x.id === pid);
      const base = p?.rawCfg || {};
      const config = {
        ...base,
        retrieval_mode: cfg.mode,
        chunk_size: cfg.chunk,
        chunk_overlap: Math.min(Number(base.chunk_overlap ?? 64), cfg.chunk - 1),
        top_k: cfg.k,
      };
      const body: Record<string, unknown> = { project_id: pid, name, config };
      if (datasetId) body.dataset_id = datasetId;
      const res = await apiFetch<{ experiments: ApiExp[]; job_id: string }>("/experiments", {
        method: "POST",
        body: JSON.stringify(body),
      });
      const mapped = res.experiments.map(mapExp);
      setS((d) => ({ ...d, exps: [...mapped, ...d.exps] }));
      const syncExps = () =>
        apiFetch<ApiPaginated<ApiExp>>("/experiments?limit=50")
          .then((expRes) => setS((d) => ({ ...d, exps: expRes.items.map(mapExp) })))
          .catch(() => {});
      const timer = setInterval(syncExps, 1500);
      pollJob(res.job_id)
        .then(async () => {
          clearInterval(timer);
          await syncExps();
        })
        .catch((err) => {
          clearInterval(timer);
          reportError(err);
          syncExps();
        });
      return mapped[0]?.id || "";
    },
    runSweep: async (pid: string, chunkSizes: number[], modes: Mode[], topKs: number[], datasetId?: string | null) => {
      const body: Record<string, unknown> = {
        project_id: pid,
        chunk_sizes: chunkSizes,
        retrieval_modes: modes,
        top_ks: topKs,
      };
      if (datasetId) body.dataset_id = datasetId;
      const res = await apiFetch<{ experiments: ApiExp[]; job_id: string }>("/experiments/sweep", {
        method: "POST",
        body: JSON.stringify(body),
      });
      const mapped = res.experiments.map(mapExp);
      setS((d) => ({ ...d, exps: [...mapped, ...d.exps] }));
      const syncExps = () =>
        apiFetch<ApiPaginated<ApiExp>>("/experiments?limit=50")
          .then((expRes) => setS((d) => ({ ...d, exps: expRes.items.map(mapExp) })))
          .catch(() => {});
      const timer = setInterval(syncExps, 1500);
      try {
        await pollJob(res.job_id);
      } finally {
        clearInterval(timer);
        await syncExps();
      }
    },
    delExp: async (id: string) => {
      await apiFetch<void>(`/experiments/${id}`, { method: "DELETE" });
      setS((d) => ({ ...d, exps: d.exps.filter((x) => x.id !== id) }));
    },
    createDataset: async (pid: string, name: string, testCases: TestCase[]) => {
      const created = await apiFetch<ApiDataset>("/datasets", {
        method: "POST",
        body: JSON.stringify({ project_id: pid, name, test_cases: testCases }),
      });
      const mapped = mapDataset(created);
      setS((d) => ({ ...d, datasets: [mapped, ...d.datasets] }));
      return mapped;
    },
    updateDataset: async (datasetId: string, patch: { name?: string; testCases?: TestCase[] }) => {
      const body: Record<string, unknown> = {};
      if (patch.name !== undefined) body.name = patch.name;
      if (patch.testCases !== undefined) body.test_cases = patch.testCases;
      const updated = await apiFetch<ApiDataset>(`/datasets/${datasetId}`, {
        method: "PATCH",
        body: JSON.stringify(body),
      });
      const mapped = mapDataset(updated);
      setS((d) => ({
        ...d,
        datasets: d.datasets.map((ds) => (ds.id === datasetId ? mapped : ds)),
      }));
      return mapped;
    },
    uploadDataset: async (pid: string, name: string, file: File) => {
      const fd = new FormData();
      fd.append("file", file);
      const params = new URLSearchParams({ project_id: pid, name });
      const created = await apiFetch<ApiDataset>(`/datasets/upload?${params.toString()}`, {
        method: "POST",
        body: fd,
      });
      const mapped = mapDataset(created);
      setS((d) => ({ ...d, datasets: [mapped, ...d.datasets] }));
      return mapped;
    },
    generateDataset: async (pid: string, name = "Generated QA Dataset", count = 6) => {
      const created = await apiFetch<ApiDataset>("/datasets/generate", {
        method: "POST",
        body: JSON.stringify({ project_id: pid, name, count }),
      });
      const mapped = mapDataset(created);
      setS((d) => ({ ...d, datasets: [mapped, ...d.datasets] }));
      return mapped;
    },
    deleteDataset: async (datasetId: string) => {
      await apiFetch<void>(`/datasets/${datasetId}`, { method: "DELETE" });
      setS((d) => ({ ...d, datasets: d.datasets.filter((ds) => ds.id !== datasetId) }));
    },
    estimateEval: async (
      pid: string,
      opts?: {
        datasetId?: string | null;
        sampleSize?: number | null;
        categories?: string[];
        metrics?: string[];
        pipelineVersion?: number;
        includeRuleFaithfulness?: boolean;
      },
    ): Promise<EvaluationEstimate> => {
      const body: Record<string, unknown> = { project_id: pid };
      if (opts?.datasetId) body.dataset_id = opts.datasetId;
      if (opts?.sampleSize) body.sample_size = opts.sampleSize;
      if (opts?.categories?.length) body.categories = opts.categories;
      if (opts?.metrics?.length) body.metrics = opts.metrics;
      if (opts?.pipelineVersion) body.pipeline_version = opts.pipelineVersion;
      if (opts?.includeRuleFaithfulness !== undefined) {
        body.include_rule_faithfulness = opts.includeRuleFaithfulness;
      }
      return apiFetch<EvaluationEstimate>("/evaluations/estimate", {
        method: "POST",
        body: JSON.stringify(body),
      });
    },
    runEval: async (
      pid: string,
      opts?: {
        datasetId?: string | null;
        autoGenerate?: boolean;
        pipelineVersion?: number;
        sampleSize?: number | null;
        categories?: string[];
        metrics?: string[];
        includeRuleFaithfulness?: boolean;
      },
    ) => {
      const body: Record<string, unknown> = { project_id: pid };
      if (opts?.datasetId) body.dataset_id = opts.datasetId;
      if (opts?.autoGenerate) body.auto_generate = true;
      if (opts?.pipelineVersion) body.pipeline_version = opts.pipelineVersion;
      if (opts?.sampleSize) body.sample_size = opts.sampleSize;
      if (opts?.categories?.length) body.categories = opts.categories;
      if (opts?.metrics?.length) body.metrics = opts.metrics;
      if (opts?.includeRuleFaithfulness !== undefined) {
        body.include_rule_faithfulness = opts.includeRuleFaithfulness;
      }
      const res = await apiFetch<{ evaluation: ApiEval; job_id: string }>("/evaluations/run", {
        method: "POST",
        body: JSON.stringify(body),
      });
      const mapped = mapEval(res.evaluation);
      setS((d) => ({ ...d, evals: [mapped, ...d.evals] }));

      // Poll live evaluation run every 1.5s until terminal state
      while (true) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        try {
          const live = await apiFetch<ApiEval>(`/evaluations/${mapped.id}`);
          const liveMapped = mapEval(live);
          setS((d) => ({
            ...d,
            evals: d.evals.map((x) => (x.id === mapped.id ? liveMapped : x)),
          }));
          if (live.status !== "running") break;
        } catch {
          break;
        }
      }
      const [evalRes, dsRes] = await Promise.all([
        apiFetch<ApiPaginated<ApiEval>>("/evaluations?limit=50"),
        apiFetch<ApiPaginated<ApiDataset>>("/datasets?limit=100"),
      ]);
      setS((d) => ({
        ...d,
        evals: evalRes.items.map(mapEval),
        datasets: dsRes.items.map(mapDataset),
      }));
    },
    resumeEval: async (id: string) => {
      const res = await apiFetch<{ evaluation: ApiEval; job_id: string }>(
        `/evaluations/${id}/resume`,
        { method: "POST" },
      );
      const mapped = mapEval(res.evaluation);
      setS((d) => ({
        ...d,
        evals: d.evals.map((x) => (x.id === id ? mapped : x)),
      }));
      while (true) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        try {
          const live = await apiFetch<ApiEval>(`/evaluations/${id}`);
          const liveMapped = mapEval(live);
          setS((d) => ({
            ...d,
            evals: d.evals.map((x) => (x.id === id ? liveMapped : x)),
          }));
          if (live.status !== "running") break;
        } catch {
          break;
        }
      }
      const evalRes = await apiFetch<ApiPaginated<ApiEval>>("/evaluations?limit=50");
      setS((d) => ({ ...d, evals: evalRes.items.map(mapEval) }));
    },
    retryIncompleteEval: async (id: string) => {
      const res = await apiFetch<{ evaluation: ApiEval; job_id: string }>(
        `/evaluations/${id}/retry-incomplete`,
        { method: "POST" },
      );
      const mapped = mapEval(res.evaluation);
      setS((d) => ({
        ...d,
        evals: d.evals.map((x) => (x.id === id ? mapped : x)),
      }));
      while (true) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        try {
          const live = await apiFetch<ApiEval>(`/evaluations/${id}`);
          const liveMapped = mapEval(live);
          setS((d) => ({
            ...d,
            evals: d.evals.map((x) => (x.id === id ? liveMapped : x)),
          }));
          if (live.status !== "running") break;
        } catch {
          break;
        }
      }
      const evalRes = await apiFetch<ApiPaginated<ApiEval>>("/evaluations?limit=50");
      setS((d) => ({ ...d, evals: evalRes.items.map(mapEval) }));
    },
    cancelEval: async (id: string) => {
      const updated = await apiFetch<ApiEval>(`/evaluations/${id}/cancel`, { method: "POST" });
      const mapped = mapEval(updated);
      setS((d) => ({
        ...d,
        evals: d.evals.map((x) => (x.id === id ? mapped : x)),
      }));
    },
    setBaseline: async (id: string) => {
      await apiFetch<ApiEval>(`/evaluations/${id}/baseline`, { method: "POST" });
      const evalRes = await apiFetch<ApiPaginated<ApiEval>>("/evaluations?limit=50");
      setS((d) => ({ ...d, evals: evalRes.items.map(mapEval) }));
    },
    delEval: async (id: string) => {
      await apiFetch<void>(`/evaluations/${id}`, { method: "DELETE" });
      setS((d) => ({ ...d, evals: d.evals.filter((x) => x.id !== id) }));
    },
    delTrace: async (id: string) => {
      await apiFetch<void>(`/traces/${id}`, { method: "DELETE" });
      setS((d) => ({ ...d, traces: d.traces.filter((x) => x.id !== id) }));
    },
    runSecurity: async (pid: string) => {
      const res = await apiFetch<{ report: ApiReport; job_id: string }>("/security/run", {
        method: "POST",
        body: JSON.stringify({ project_id: pid }),
      });
      const mapped = mapReport(res.report);
      setS((d) => ({ ...d, reports: [mapped, ...d.reports] }));
      await pollJob(res.job_id);
      const repRes = await apiFetch<ApiPaginated<ApiReport>>("/security/reports?limit=50");
      setS((d) => ({ ...d, reports: repRes.items.map(mapReport) }));
    },
    saveSettings: async (p: Partial<Settings>) => {
      const res = await apiFetch<ApiSettings>("/settings", {
        method: "PATCH",
        body: JSON.stringify({
          pii_masking: p.pii,
          output_guard: p.guard,
          simulate_groq_failure: p.simFail,
        }),
      });
      setS((d) => ({
        ...d,
        settings: {
          ...d.settings,
          simFail: res.simulate_groq_failure,
          pii: res.pii_masking,
          guard: res.output_guard,
        },
      }));
    },
    saveProviderKeys: async (groqApiKey: string, geminiApiKey: string) => {
      const res = await apiFetch<ApiSettings>("/settings/provider-keys", {
        method: "PUT",
        body: JSON.stringify({
          groq_api_key: groqApiKey || undefined,
          gemini_api_key: geminiApiKey || undefined,
        }),
      });
      setS((d) => ({
        ...d,
        settings: {
          ...d.settings,
          groq: "",
          gemini: "",
          hasGroqKey: res.has_groq_key,
          groqLast4: res.groq_key_last4,
          hasGeminiKey: res.has_gemini_key,
          geminiLast4: res.gemini_key_last4,
        },
      }));
    },
  };
}

const Ctx = createContext<ReturnType<typeof useStore> | null>(null);
export function Provider({ children }: { children: React.ReactNode }) {
  return <Ctx.Provider value={useStore()}>{children}</Ctx.Provider>;
}
export const useApp = () => useContext(Ctx)!;
