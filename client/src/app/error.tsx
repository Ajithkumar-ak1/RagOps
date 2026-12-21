"use client";
import { useEffect } from "react";
import Link from "next/link";
import { ErrorBanner } from "@/components/ErrorBanner";
import { toAppError } from "@/lib/errors";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    // Keep silent in production UI; surface via ErrorBanner
  }, [error]);

  return (
    <main className="auth">
      <div className="card" style={{ maxWidth: 480 }}>
        <h1 className="h1" style={{ marginBottom: 12 }}>Something went wrong</h1>
        <ErrorBanner error={toAppError(error)} onRetry={reset} />
        <div className="row">
          <button type="button" className="btn a" onClick={reset}>Try again</button>
          <Link href="/" className="btn">Home</Link>
        </div>
      </div>
    </main>
  );
}
