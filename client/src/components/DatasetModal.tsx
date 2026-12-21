"use client";
import { useState } from "react";
import { ErrorBanner } from "@/components/ErrorBanner";
import { Empty, Modal } from "@/components/ui";
import { AppErrorModel, toAppError } from "@/lib/errors";
import { Dataset, TestCase, useApp } from "@/lib/store";

type DraftCase = {
  question: string;
  reference_answer: string;
  reference_chunk_ids: string;
  expected_behavior: string;
  category: string;
};

function toDraft(tc: TestCase): DraftCase {
  return {
    question: tc.question,
    reference_answer: tc.reference_answer || "",
    reference_chunk_ids: (tc.reference_chunk_ids || []).join(", "),
    expected_behavior: tc.expected_behavior || "answer",
    category: tc.category || "",
  };
}

function fromDraft(d: DraftCase): TestCase {
  const chunks = d.reference_chunk_ids
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  return {
    question: d.question.trim(),
    reference_answer: d.reference_answer.trim() || null,
    reference_chunk_ids: chunks,
    expected_behavior: d.expected_behavior.trim() || "answer",
    category: d.category.trim() || null,
  };
}

export function DatasetModal({
  open,
  projectId,
  dataset,
  onClose,
  onSelectDataset,
}: {
  open: boolean;
  projectId: string;
  dataset: Dataset | null;
  onClose: () => void;
  onSelectDataset: (id: string) => void;
}) {
  const { createDataset, updateDataset, uploadDataset, deleteDataset } = useApp();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [tab, setTab] = useState<"view" | "edit" | "create" | "upload">(
    dataset ? "view" : "create",
  );
  const [name, setName] = useState(dataset?.name || "");
  const [cases, setCases] = useState<DraftCase[]>(
    dataset?.testCases.length
      ? dataset.testCases.map(toDraft)
      : [{ question: "", reference_answer: "", reference_chunk_ids: "", expected_behavior: "answer", category: "" }],
  );
  const [uploadName, setUploadName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<AppErrorModel | null>(null);

  if (!open) return null;

  const startEdit = () => {
    if (!dataset) return;
    setName(dataset.name);
    setCases(
      dataset.testCases.length
        ? dataset.testCases.map(toDraft)
        : [{ question: "", reference_answer: "", reference_chunk_ids: "", expected_behavior: "answer", category: "" }],
    );
    setErr(null);
    setTab("edit");
  };

  const startCreate = () => {
    setName("");
    setCases([{ question: "", reference_answer: "", reference_chunk_ids: "", expected_behavior: "answer", category: "" }]);
    setErr(null);
    setTab("create");
  };

  const updateRow = (idx: number, patch: Partial<DraftCase>) => {
    setCases((prev) => prev.map((c, i) => (i === idx ? { ...c, ...patch } : c)));
  };

  const removeRow = (idx: number) => {
    setCases((prev) => (prev.length > 1 ? prev.filter((_, i) => i !== idx) : prev));
  };

  const addRow = () => {
    setCases((prev) => [
      ...prev,
      { question: "", reference_answer: "", reference_chunk_ids: "", expected_behavior: "answer", category: "" },
    ]);
  };

  const handleDeleteDataset = async () => {
    if (!dataset) return;
    setBusy(true);
    setErr(null);
    try {
      await deleteDataset(dataset.id);
      setConfirmDelete(false);
      onClose();
    } catch (ex) {
      setErr(toAppError(ex));
    } finally {
      setBusy(false);
    }
  };

  const handleSaveEdit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!dataset) return;
    const valid = cases.map(fromDraft).filter((c) => c.question.length > 0);
    if (!name.trim() || valid.length === 0) return;
    setBusy(true);
    setErr(null);
    try {
      await updateDataset(dataset.id, { name: name.trim(), testCases: valid });
      setTab("view");
    } catch (ex) {
      setErr(toAppError(ex));
    } finally {
      setBusy(false);
    }
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    const valid = cases.map(fromDraft).filter((c) => c.question.length > 0);
    if (!name.trim() || valid.length === 0) return;
    setBusy(true);
    setErr(null);
    try {
      const created = await createDataset(projectId, name.trim(), valid);
      onSelectDataset(created.id);
      onClose();
    } catch (ex) {
      setErr(toAppError(ex));
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file || !uploadName.trim()) return;
    setBusy(true);
    setErr(null);
    try {
      const created = await uploadDataset(projectId, uploadName.trim(), file);
      onSelectDataset(created.id);
      onClose();
    } catch (ex) {
      setErr(toAppError(ex));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal title={dataset ? `Dataset: ${dataset.name}` : "Datasets"} onClose={onClose} wide>
      <div className="row" style={{ marginBottom: 16 }}>
        {dataset && (
          <>
            <button
              type="button"
              className={`btn sm ${tab === "view" ? "a" : ""}`}
              onClick={() => {
                setErr(null);
                setTab("view");
              }}
            >
              Questions ({dataset.testCases.length})
            </button>
            <button
              type="button"
              className={`btn sm ${tab === "edit" ? "a" : ""}`}
              onClick={startEdit}
            >
              Edit questions
            </button>
          </>
        )}
        <button
          type="button"
          className={`btn sm ${tab === "create" ? "a" : ""}`}
          onClick={startCreate}
        >
          Create dataset
        </button>
        <button
          type="button"
          className={`btn sm ${tab === "upload" ? "a" : ""}`}
          onClick={() => {
            setErr(null);
            setTab("upload");
          }}
        >
          Upload CSV / JSON
        </button>
        {dataset && (
          <button
            type="button"
            className="btn sm"
            style={{ marginLeft: "auto", color: "var(--bad, #dc2626)" }}
            disabled={busy}
            onClick={() => setConfirmDelete(true)}
          >
            Delete dataset
          </button>
        )}
      </div>

      {confirmDelete && dataset && (
        <div
          style={{
            padding: 12,
            marginBottom: 14,
            borderRadius: 8,
            border: "1px solid var(--bad, #dc2626)",
            background: "rgba(220, 38, 38, 0.08)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 12,
          }}
        >
          <span className="cap">
            Delete dataset <strong>{dataset.name}</strong> ({dataset.testCases.length} questions)?
          </span>
          <div className="row" style={{ gap: 8 }}>
            <button type="button" className="btn sm" onClick={() => setConfirmDelete(false)} disabled={busy}>
              Cancel
            </button>
            <button type="button" className="btn sm a" onClick={handleDeleteDataset} disabled={busy}>
              {busy ? "Deleting…" : "Confirm delete"}
            </button>
          </div>
        </div>
      )}

      <ErrorBanner error={err} onDismiss={() => setErr(null)} />

      {tab === "view" && (
        dataset ? (
          dataset.testCases.length ? (
            <div className="scroll">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Question</th>
                    <th>Behavior</th>
                    <th>Category</th>
                    <th>Expected answer</th>
                  </tr>
                </thead>
                <tbody>
                  {dataset.testCases.map((tc, idx) => (
                    <tr key={`${idx}-${tc.question.slice(0, 20)}`}>
                      <td className="num">{idx + 1}</td>
                      <td>{tc.question}</td>
                      <td className="cap">{tc.expected_behavior || "answer"}</td>
                      <td className="cap">{tc.category || "—"}</td>
                      <td className="cap">{tc.reference_answer || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty>This dataset has no questions yet.</Empty>
          )
        ) : (
          <Empty>Auto-generated datasets are created from your indexed documents when an evaluation runs. Create or upload a custom dataset above.</Empty>
        )
      )}

      {(tab === "edit" || tab === "create") && (
        <form onSubmit={tab === "edit" ? handleSaveEdit : handleCreate}>
          <div className="field">
            <label htmlFor="ds-name">Dataset name</label>
            <input
              id="ds-name"
              className="in"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. Support QA v1"
            />
          </div>
          <div style={{ display: "grid", gap: 12, marginBottom: 14 }}>
            {cases.map((c, idx) => (
              <div
                key={idx}
                style={{
                  padding: 12,
                  borderRadius: 10,
                  border: "1px solid var(--line)",
                  background: "var(--bg)",
                }}
              >
                <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
                  <span className="cap" style={{ fontWeight: 600 }}>
                    Question #{idx + 1}
                  </span>
                  {cases.length > 1 && (
                    <button type="button" className="btn sm" onClick={() => removeRow(idx)}>
                      Remove
                    </button>
                  )}
                </div>
                <div className="field">
                  <label htmlFor={`q-${idx}`}>Question</label>
                  <input
                    id={`q-${idx}`}
                    className="in"
                    required
                    value={c.question}
                    onChange={(e) => updateRow(idx, { question: e.target.value })}
                    placeholder="Enter evaluation question"
                  />
                </div>
                <div className="field">
                  <label htmlFor={`a-${idx}`}>Expected answer (optional)</label>
                  <input
                    id={`a-${idx}`}
                    className="in"
                    value={c.reference_answer}
                    onChange={(e) => updateRow(idx, { reference_answer: e.target.value })}
                    placeholder="Reference / ground-truth answer"
                  />
                </div>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label htmlFor={`c-${idx}`}>Source chunk IDs (optional, comma-separated)</label>
                  <input
                    id={`c-${idx}`}
                    className="in"
                    value={c.reference_chunk_ids}
                    onChange={(e) => updateRow(idx, { reference_chunk_ids: e.target.value })}
                    placeholder="chunk_1, chunk_2"
                  />
                </div>
              </div>
            ))}
          </div>
          <div className="row" style={{ justifyContent: "space-between" }}>
            <button type="button" className="btn sm" onClick={addRow}>
              + Add question
            </button>
            <div className="row">
              <button type="submit" className="btn a" disabled={busy}>
                {busy ? "Saving…" : tab === "edit" ? "Save changes" : "Create dataset"}
              </button>
              <button type="button" className="btn" onClick={onClose}>
                Cancel
              </button>
            </div>
          </div>
        </form>
      )}

      {tab === "upload" && (
        <form onSubmit={handleUpload}>
          <div className="field">
            <label htmlFor="ds-up-name">Dataset name</label>
            <input
              id="ds-up-name"
              className="in"
              required
              value={uploadName}
              onChange={(e) => setUploadName(e.target.value)}
              placeholder="e.g. Golden QA Set"
            />
          </div>
          <div className="field">
            <label htmlFor="ds-file">CSV or JSON file</label>
            <input
              id="ds-file"
              type="file"
              accept=".csv,.json"
              className="in"
              style={{ paddingTop: 9 }}
              required
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
            <span className="cap">
              CSV columns: question, reference_answer, reference_chunk_ids. JSON: array of objects or {"{ test_cases: [...] }"}.
            </span>
          </div>
          <div className="row">
            <button type="submit" className="btn a" disabled={busy || !file}>
              {busy ? "Uploading…" : "Upload dataset"}
            </button>
            <button type="button" className="btn" onClick={onClose}>
              Cancel
            </button>
          </div>
        </form>
      )}
    </Modal>
  );
}
