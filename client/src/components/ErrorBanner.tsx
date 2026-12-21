"use client";
import { AlertTriangle, RefreshCw, X } from "lucide-react";
import { AppErrorModel } from "@/lib/errors";

export function ErrorBanner({
  error,
  onDismiss,
  onRetry,
}: {
  error: AppErrorModel | null;
  onDismiss?: () => void;
  onRetry?: () => void;
}) {
  if (!error) return null;
  return (
    <div
      role="alert"
      style={{
        display: "flex",
        alignItems: "flex-start",
        gap: 12,
        padding: "12px 14px",
        marginBottom: 14,
        borderRadius: 10,
        border: "1px solid color-mix(in srgb, var(--bad) 45%, transparent)",
        background: "color-mix(in srgb, var(--bad) 8%, var(--bg2))",
      }}
    >
      <AlertTriangle size={18} style={{ color: "var(--bad)", flexShrink: 0, marginTop: 2 }} />
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontWeight: 600, fontSize: 14, color: "var(--bad)" }}>{error.title}</div>
        <div style={{ fontSize: 13.5, marginTop: 2, wordBreak: "break-word" }}>{error.message}</div>
      </div>
      <div className="row" style={{ gap: 6, flexShrink: 0 }}>
        {onRetry && error.retryable && (
          <button type="button" className="btn sm" onClick={onRetry}>
            <RefreshCw size={13} /> Retry
          </button>
        )}
        {onDismiss && (
          <button
            type="button"
            className="btn sm"
            onClick={onDismiss}
            aria-label="Dismiss error"
            style={{ padding: "4px 8px" }}
          >
            <X size={14} />
          </button>
        )}
      </div>
    </div>
  );
}
