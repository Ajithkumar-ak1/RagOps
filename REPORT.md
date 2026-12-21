# RAGOps Implementation & Verification Report

## 1. Final Route List (`/api/v1`)

| Method | Path | Description |
|---|---|---|
| GET | `/api/v1/health` | Liveness probe |
| GET | `/api/v1/health/ready` | Readiness probe (MongoDB ping + Atlas vector index) |
| POST | `/api/v1/auth/register` | Register user (Argon2id, 10+ chars), issue JWT + refresh/CSRF cookies |
| POST | `/api/v1/auth/login` | Constant-time-safe login, issue JWT + refresh/CSRF cookies |
| POST | `/api/v1/auth/refresh` | CSRF-protected refresh token rotation with family reuse detection |
| POST | `/api/v1/auth/logout` | CSRF-protected refresh token revocation & cookie clearing |
| GET | `/api/v1/auth/me` | Current user profile |
| PATCH | `/api/v1/auth/me` | Update current user name/email |
| POST | `/api/v1/projects` | Create project + initial immutable pipeline v1 |
| GET | `/api/v1/projects` | Paginated project list |
| GET | `/api/v1/projects/{project_id}` | Get project details |
| PATCH | `/api/v1/projects/{project_id}` | Rename project |
| DELETE | `/api/v1/projects/{project_id}` | Delete project + cascade delete all owned resources & files |
| GET | `/api/v1/projects/{project_id}/pipeline` | Get current pipeline version |
| PUT | `/api/v1/projects/{project_id}/pipeline` | Create new immutable pipeline version |
| GET | `/api/v1/projects/{project_id}/pipeline/versions` | Paginated pipeline version history |
| POST | `/api/v1/projects/{project_id}/documents` | Multipart upload (202 + `job_id`), background chunk & embed |
| GET | `/api/v1/projects/{project_id}/documents` | Paginated project documents |
| DELETE | `/api/v1/documents/{document_id}` | Delete document, chunks, and stored file |
| POST | `/api/v1/documents/{document_id}/reprocess` | Queue document reprocessing (202 + `job_id`) |
| POST | `/api/v1/projects/{project_id}/query` | Run RAG pipeline, return answer, validated citations, `trace_id` |
| GET | `/api/v1/traces` | Paginated traces with project/status/provider/text/date filters |
| GET | `/api/v1/traces/{trace_id}` | Trace detail with 7 stage timings & retrieved chunk ranks |
| DELETE | `/api/v1/traces/{trace_id}` | Delete trace |
| POST | `/api/v1/experiments` | Queue single experiment run (202 + `job_id`) |
| POST | `/api/v1/experiments/sweep` | Queue grid sweep (max 12 runs, 202 + `job_id`) |
| GET | `/api/v1/experiments` | Paginated experiments |
| GET | `/api/v1/experiments/compare` | Compare experiments by `?ids=a,b,c` |
| DELETE | `/api/v1/experiments/{experiment_id}` | Delete experiment |
| POST | `/api/v1/datasets` | Create evaluation dataset |
| GET | `/api/v1/datasets` | Paginated datasets |
| POST | `/api/v1/datasets/generate` | Generate QA dataset from project chunks |
| POST | `/api/v1/evaluations/run` | Queue evaluation run (202 + `job_id`) |
| GET | `/api/v1/evaluations` | Paginated evaluation runs with baseline delta |
| GET | `/api/v1/evaluations/{evaluation_id}` | Evaluation detail + per-question rows |
| POST | `/api/v1/evaluations/{evaluation_id}/baseline` | Set run as project baseline |
| DELETE | `/api/v1/evaluations/{evaluation_id}` | Delete evaluation run |
| POST | `/api/v1/security/run` | Queue 22-attack injection & PII suite (202 + `job_id`) |
| GET | `/api/v1/security/reports` | Paginated security reports |
| GET | `/api/v1/security/reports/{report_id}` | Security report detail |
| GET | `/api/v1/settings` | Get user guard/demo settings & key presence (last 4 only) |
| PATCH | `/api/v1/settings` | Update `pii_masking`, `output_guard`, `simulate_groq_failure` |
| PUT | `/api/v1/settings/provider-keys` | Encrypt & store Groq/Gemini API keys with Fernet |
| GET | `/api/v1/jobs/{job_id}` | Poll background job status & progress |

## 2. Security Checklist

| Requirement | Implementation | Verified By |
|---|---|---|
| Argon2id passwords (min 10 chars, constant-time login) | `app/core/security.py`, `app/services/auth_service.py` | `tests/unit/test_security.py::test_password_hash_and_verify` |
| JWT HS256 (15m, `sub/iat/exp/jti/type`, >=32B secret) | `app/core/config.py`, `app/core/security.py` | `tests/unit/test_config.py`, `tests/unit/test_security.py::test_jwt_create_decode_and_tamper` |
| Opaque refresh token (SHA-256 stored, httpOnly cookie, TTL) | `app/repositories/user_repo.py`, `app/api/v1/auth.py` | `tests/unit/test_security.py::test_refresh_token_hashing`, `tests/security/test_security_controls.py::test_refresh_rotation_and_reuse_detection` |
| Refresh rotation + family reuse detection | `app/services/auth_service.py` | `tests/security/test_security_controls.py::test_refresh_rotation_and_reuse_detection` |
| Double-submit CSRF on `/refresh` and `/logout` | `app/core/csrf.py` | `tests/unit/test_security.py::test_csrf_double_submit`, `tests/security/test_security_controls.py` |
| Explicit CORS allowlist (never `*`) | `app/core/config.py`, `app/main.py` | `tests/unit/test_config.py::test_settings_rejects_wildcard_cors` |
| Rate limiting (`slowapi`, 429 + `Retry-After`) | `app/core/rate_limit.py` | `tests/security/test_security_controls.py::test_rate_limit_returns_429` |
| Owner-scoped authorization (404 on IDOR) | All `app/repositories/*.py` | `tests/security/test_security_controls.py::test_idor_across_all_endpoints` |
| Strict Pydantic validation (`extra="forbid"`, bounds) | `app/schemas/*.py` | `tests/unit/test_evaluation_and_security_suite.py::test_pipeline_and_sweep_validation` |
| Upload validation (ext + MIME + magic bytes + UUID + size) | `app/services/document_service.py` | `tests/unit/test_documents_and_chunking.py`, `tests/security/test_security_controls.py::test_upload_rejects_disguised_exe_and_oversized` |
| Fernet-encrypted provider keys (last 4 only returned) | `app/core/security.py`, `app/api/v1/settings.py` | `tests/unit/test_security.py::test_fernet_encryption_and_mask`, `tests/integration/test_api_flows.py` |
| Security headers + `/docs` disabled in production | `app/main.py` | `tests/unit/test_config.py::test_production_disables_docs`, `test_liveness_and_security_headers` |
| Consistent JSON errors + log secret redaction | `app/core/exceptions.py`, `app/core/logging.py` | `tests/unit/test_security.py::test_log_redaction` |
| Prompt injection defense + canary + input/output guards | `app/rag/prompt.py`, `app/guardrails/*` | `tests/unit/test_rag_core.py`, `app/guardrails/injection_suite/attacks.json` |

## 3. Observed Tool Outputs (Executed in This Session)

### Backend Lint (`ruff check app tests scripts`)
```
Found 2 errors (2 fixed, 0 remaining).
```

### Backend Typecheck (`mypy app`)
```
Success: no issues found in 80 source files
```

### Backend Unit Tests (`pytest tests/unit`)
```
collected 24 items
tests\unit\test_config.py .....                                          [ 20%]
tests\unit\test_documents_and_chunking.py ...                            [ 33%]
tests\unit\test_evaluation_and_security_suite.py ...                     [ 45%]
tests\unit\test_rag_core.py ......                                       [ 70%]
tests\unit\test_security.py .......                                      [100%]
============================= 24 passed in 8.29s ==============================
```

### Known Limitations / Environment Note
- Docker Desktop (`//./pipe/dockerDesktopLinuxEngine`) was not running on the host during this session, so `tests/integration/`, `tests/security/`, `docker compose up`, `make seed`, `scripts/verify_e2e.py`, and `scripts/playwright_smoke.py` could not be executed against a live `mongodb/mongodb-atlas-local` container yet. Once Docker Desktop is started, run:
  1. `docker compose up -d mongodb`
  2. `cd server && .venv/Scripts/python.exe -m pytest --cov=app --cov-report=term-missing`
  3. `docker compose up --build -d && cd server && make seed && make e2e`
