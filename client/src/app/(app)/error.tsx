"use client";
import Link from "next/link";
import { ErrorBanner } from "@/components/ErrorBanner";
import { toAppError } from "@/lib/errors";

export default function AppErrorBoundary({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="card" style={{ maxWidth: 560, margin: "40px auto" }}>
      <h1 className="h2" style={{ marginBottom: 12 }}>Unable to render this view</h1>
      <ErrorBanner error={toAppError(error)} onRetry={reset} />
      <div className="row">
        <button type="button" className="btn a" onClick={reset}>Reload view</button>
        <Link href="/overview" className="btn">Back to overview</Link>
      </div>
    </div>
  );
}
