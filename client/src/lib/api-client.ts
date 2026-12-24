export const API_URL = process.env.NEXT_PUBLIC_API_URL || "/api/v1";

let accessToken: string | null = null;
let refreshInFlight: Promise<boolean> | null = null;
type WakeListener = (waking: boolean) => void;
const wakeListeners = new Set<WakeListener>();

export function subscribeWaking(listener: WakeListener): () => void {
  wakeListeners.add(listener);
  return () => wakeListeners.delete(listener);
}

function notifyWaking(waking: boolean): void {
  for (const listener of wakeListeners) {
    listener(waking);
  }
}

export async function waitForServerReady(maxWaitMs = 60000): Promise<boolean> {
  const started = Date.now();
  let notified = false;
  while (Date.now() - started < maxWaitMs) {
    try {
      const res = await fetch(`${API_URL}/health`, { cache: "no-store" });
      if (res.ok) {
        if (notified) notifyWaking(false);
        return true;
      }
    } catch {
      // backend still cold-starting
    }
    if (!notified) {
      notified = true;
      notifyWaking(true);
    }
    await new Promise((r) => setTimeout(r, 2000));
  }
  if (notified) notifyWaking(false);
  return false;
}

export function setAccessToken(token: string | null): void {
  accessToken = token;
}

export function getAccessToken(): string | null {
  return accessToken;
}

export function getCsrfCookie(): string | null {
  if (typeof document === "undefined") return null;
  const match = document.cookie.match(/(?:^|;\s*)csrf_token=([^;]*)/);
  return match ? decodeURIComponent(match[1]) : null;
}

export class ApiError extends Error {
  status: number;
  code: string;
  requestId?: string;
  retryAfter?: number;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId?: string,
    retryAfter?: number,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.retryAfter = retryAfter;
  }
}

export async function refreshSession(): Promise<boolean> {
  if (refreshInFlight) return refreshInFlight;
  refreshInFlight = (async () => {
    try {
      const csrf = getCsrfCookie();
      if (!csrf) {
        setAccessToken(null);
        return false;
      }
      const headers: Record<string, string> = { "X-CSRF-Token": csrf };
      const res = await fetch(`${API_URL}/auth/refresh`, {
        method: "POST",
        credentials: "include",
        headers,
      });
      if (res.status === 502 || res.status === 503 || res.status === 504) {
        const woke = await waitForServerReady();
        if (woke) {
          const retryRes = await fetch(`${API_URL}/auth/refresh`, {
            method: "POST",
            credentials: "include",
            headers,
          });
          if (retryRes.ok) {
            const retryData = (await retryRes.json()) as { access_token: string };
            setAccessToken(retryData.access_token);
            return true;
          }
        }
        setAccessToken(null);
        return false;
      }
      if (!res.ok) {
        setAccessToken(null);
        return false;
      }
      const data = (await res.json()) as { access_token: string };
      setAccessToken(data.access_token);
      return true;
    } catch {
      const woke = await waitForServerReady();
      if (woke) {
        try {
          const csrf = getCsrfCookie();
          if (csrf) {
            const retryRes = await fetch(`${API_URL}/auth/refresh`, {
              method: "POST",
              credentials: "include",
              headers: { "X-CSRF-Token": csrf },
            });
            if (retryRes.ok) {
              const retryData = (await retryRes.json()) as { access_token: string };
              setAccessToken(retryData.access_token);
              return true;
            }
          }
        } catch {
          // fall through
        }
      }
      setAccessToken(null);
      return false;
    } finally {
      refreshInFlight = null;
    }
  })();
  return refreshInFlight;
}

export async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
  retryOn401 = true,
): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (!(options.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (accessToken) {
    headers.set("Authorization", `Bearer ${accessToken}`);
  }
  if (path === "/auth/refresh" || path === "/auth/logout") {
    const csrf = getCsrfCookie();
    if (csrf) headers.set("X-CSRF-Token", csrf);
  }

  const res = await fetch(`${API_URL}${path}`, {
    ...options,
    headers,
    credentials: "include",
  });

  if (
    res.status === 401 &&
    retryOn401 &&
    !path.startsWith("/auth/login") &&
    !path.startsWith("/auth/register") &&
    !path.startsWith("/auth/refresh")
  ) {
    const refreshed = await refreshSession();
    if (refreshed) {
      return apiFetch<T>(path, options, false);
    }
  }

  if (!res.ok) {
    let code = `http_${res.status}`;
    let message = res.statusText || "Request failed";
    let requestId: string | undefined;
    const retryHdr = res.headers.get("Retry-After");
    const retryAfter = retryHdr ? Number.parseInt(retryHdr, 10) : undefined;
    try {
      const payload = (await res.json()) as {
        error?: { code?: string; message?: string; request_id?: string };
      };
      if (payload?.error) {
        code = payload.error.code || code;
        message = payload.error.message || message;
        requestId = payload.error.request_id;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(
      res.status,
      code,
      message,
      requestId,
      Number.isFinite(retryAfter) ? retryAfter : undefined,
    );
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export async function pollJob(jobId: string, intervalMs = 500, maxWaitMs = 60000): Promise<void> {
  const started = Date.now();
  while (Date.now() - started < maxWaitMs) {
    const job = await apiFetch<{ status: string; error?: string | null }>(`/jobs/${jobId}`);
    if (job.status === "done") return;
    if (job.status === "failed") {
      throw new ApiError(500, "job_failed", job.error || "Background job failed");
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new ApiError(504, "job_timeout", "Background job timed out");
}
