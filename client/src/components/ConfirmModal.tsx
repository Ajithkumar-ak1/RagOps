"use client";
import { Modal } from "./ui";

export function ConfirmModal({
  open,
  title,
  message,
  confirmLabel = "Confirm",
  cancelLabel = "Cancel",
  tone = "danger",
  busy = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  tone?: "danger" | "default";
  busy?: boolean;
  onConfirm: () => void | Promise<void>;
  onCancel: () => void;
}) {
  if (!open) return null;
  return (
    <Modal title={title} onClose={() => { if (!busy) onCancel(); }}>
      <p className="cap p15" style={{ marginBottom: 20, lineHeight: 1.5 }}>{message}</p>
      <div className="row" style={{ justifyContent: "flex-end", gap: 10 }}>
        <button type="button" className="btn" disabled={busy} onClick={onCancel}>
          {cancelLabel}
        </button>
        <button
          type="button"
          className={tone === "danger" ? "btn" : "btn a"}
          disabled={busy}
          onClick={onConfirm}
          style={
            tone === "danger"
              ? {
                  background: "var(--bad)",
                  borderColor: "var(--bad)",
                  color: "#fff",
                }
              : undefined
          }
        >
          {busy ? "Working…" : confirmLabel}
        </button>
      </div>
    </Modal>
  );
}
