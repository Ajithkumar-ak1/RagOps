import { ApiError } from "./api-client";

export type ErrorCategory =
  | "validation"
  | "auth"
  | "forbidden"
  | "not_found"
  | "conflict"
  | "payload"
  | "rate_limit"
  | "job"
  | "network"
  | "server";

export interface AppErrorModel {
  title: string;
  message: string;
  code: string;
  status: number;
  category: ErrorCategory;
  requestId?: string;
  retryAfter?: number;
  retryable: boolean;
}

const CODE_TITLES: Record<string, { title: string; category: ErrorCategory }> = {
  validation_error: { title: "Invalid input", category: "validation" },
  bad_request: { title: "Invalid request", category: "validation" },
  invalid_id: { title: "Invalid identifier", category: "validation" },
  unsupported_file_type: { title: "Unsupported file type", category: "validation" },
  invalid_file_content: { title: "Invalid file content", category: "validation" },
  invalid_mime_type: { title: "Invalid file MIME type", category: "validation" },
  empty_file: { title: "Empty file", category: "validation" },
  doc_limit_exceeded: { title: "Document limit reached", category: "validation" },
  embedding_mismatch: { title: "Embedding index mismatch", category: "validation" },
  no_chunks: { title: "No indexed chunks", category: "validation" },
  no_documents: { title: "No documents indexed", category: "validation" },
  missing_api_key: { title: "API key required", category: "validation" },
  unauthorized: { title: "Authentication required", category: "auth" },
  forbidden: { title: "Access denied", category: "forbidden" },
  not_found: { title: "Not found", category: "not_found" },
  conflict: { title: "Already exists", category: "conflict" },
  payload_too_large: { title: "File too large", category: "payload" },
  rate_limit_exceeded: { title: "Too many requests", category: "rate_limit" },
  job_failed: { title: "Background job failed", category: "job" },
  job_timeout: { title: "Background job timed out", category: "job" },
  network_error: { title: "Connection error", category: "network" },
  internal_error: { title: "Server error", category: "server" },
};

export function toAppError(err: unknown, fallbackMessage = "Something went wrong."): AppErrorModel {
  if (err instanceof ApiError) {
    const mapped = CODE_TITLES[err.code];
    let category: ErrorCategory = mapped?.category ?? "server";
    let title = mapped?.title ?? "Request failed";

    if (!mapped) {
      if (err.status === 400 || err.status === 422) {
        category = "validation";
        title = "Validation error";
      } else if (err.status === 401) {
        category = "auth";
        title = "Authentication failed";
      } else if (err.status === 403) {
        category = "forbidden";
        title = "Access denied";
      } else if (err.status === 404) {
        category = "not_found";
        title = "Resource not found";
      } else if (err.status === 409) {
        category = "conflict";
        title = "Conflict";
      } else if (err.status === 413) {
        category = "payload";
        title = "Payload too large";
      } else if (err.status === 429) {
        category = "rate_limit";
        title = "Rate limit exceeded";
      }
    }

    const msg =
      err.status === 429 && err.retryAfter
        ? `${err.message} Try again in ${err.retryAfter}s.`
        : err.message;

    return {
      title,
      message: msg,
      code: err.code,
      status: err.status,
      category,
      requestId: err.requestId,
      retryAfter: err.retryAfter,
      retryable: err.status >= 500 || err.status === 429 || err.code === "job_timeout",
    };
  }

  if (err instanceof TypeError) {
    return {
      title: "Network error",
      message: "Unable to reach the RAGOps API server. Check that the server is running.",
      code: "network_error",
      status: 0,
      category: "network",
      retryable: true,
    };
  }

  if (err instanceof Error) {
    return {
      title: "Unexpected error",
      message: err.message || fallbackMessage,
      code: "client_error",
      status: 0,
      category: "server",
      retryable: false,
    };
  }

  return {
    title: "Unexpected error",
    message: fallbackMessage,
    code: "unknown_error",
    status: 0,
    category: "server",
    retryable: false,
  };
}
