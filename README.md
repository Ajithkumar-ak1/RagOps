# RAGOps

Pre-deployment workbench for RAG pipelines: upload documents, configure retrieval/LLM/guardrail pipelines, run parameter sweeps, evaluate answer quality with RAGAS + deterministic retrieval metrics, inspect stage-by-stage traces, and run prompt-injection security suites.

## Architecture

- **Server (`server/`)**: Python 3.12, FastAPI, Pydantic v2, PyMongo Async (`AsyncMongoClient`), `mongodb/mongodb-atlas-local` (`$vectorSearch` + `rank_bm25` + RRF k=60, with automatic in-process cosine similarity fallback on standard local MongoDB), Groq primary + Gemini fallback LLM router, Gemini `gemini-embedding-2` (768 dims), Presidio + spaCy PII guardrails, RAGAS evaluation with Groq judge + MongoDB cache.
- **Frontend (`client/`)**: Next.js App Router (`ragops` v0.2.0), in-memory Bearer token + httpOnly refresh cookie + double-submit `csrf_token` cookie, single-flight 401 refresh, and job polling.

## Quick Start (Docker Compose)

Docker Compose starts `mongodb/mongodb-atlas-local` (with native `$vectorSearch`), the FastAPI backend, and the Next.js frontend:

```bash
docker compose up --build
```

Seed the database (offline deterministic providers, or omit `--offline` when `GEMINI_API_KEY` and `GROQ_API_KEY` are set):

```bash
cd server
make seed
```

- **Frontend**: `http://localhost:3000`
- **Backend API**: `http://localhost:8000/api/v1` (Swagger `/docs` in non-production)
- **Health Endpoints**:
  - Liveness: `GET /api/v1/health`
  - Readiness: `GET /api/v1/health/ready` (verifies MongoDB connectivity; returns `200` with `mongo_ok` on local MongoDB or `503` if MongoDB is unreachable)
- **Demo Credentials**:
  - Email: `demo@ragops.dev`
  - Password: `RagOpsDemo!2026#` (override via `DEMO_USER_PASSWORD`)

## Local Development (Without Docker)

When running locally without Docker (`mongodb/mongodb-atlas-local`), connect to a standard local MongoDB instance (`mongodb://localhost:27017/?directConnection=true`). Dense retrieval automatically falls back to in-process cosine similarity when Atlas `$vectorSearch` is unavailable.

Set `OFFLINE_MODE=true` in `server/.env` (the default in `server/.env.example`) for deterministic offline embeddings, LLM responses, and evaluation without external API keys. Set `OFFLINE_MODE=false` with `GEMINI_API_KEY` and `GROQ_API_KEY` to use live providers.

`server/Makefile` detects Windows (`OS=Windows_NT` -> `.venv/Scripts/python.exe`) vs Linux/macOS (`.venv/bin/python`) automatically.

```bash
# Server (Windows PowerShell)
cd server
copy .env.example .env
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
.venv/Scripts/python.exe -m spacy download en_core_web_sm
make dev

# Server (Linux / macOS)
cd server
cp .env.example .env
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m spacy download en_core_web_sm
make dev

# Frontend
cd client
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1 npm run dev
```

## Security

- **Free-Tier LLM Provider Notice**: Free-tier LLM providers (Groq / Gemini) may use submitted prompts and document excerpts to improve their models. Do not upload confidential, proprietary, or sensitive documents.

- **Password Hashing**: Argon2id (`argon2-cffi`) with constant-time dummy verification on unknown emails and password complexity enforcement (`min_length=10`, uppercase, lowercase, digit); duplicate-email registration returns a generic conflict message to prevent enumeration.
- **JWT & Refresh Rotation with Reuse Detection**: Short-lived 15-minute access JWTs (`sub`, `iat`, `exp`, `jti`, `type`) held in memory only; opaque refresh tokens stored as SHA-256 hashes in `refresh_tokens` inside `HttpOnly`, `SameSite=Lax`, `Path=/api/v1/auth` cookies. Refreshing rotates the token and revokes the entire `family_id` on replay/reuse.
- **CSRF Protection**: Double-submit `csrf_token` cookie paired with `X-CSRF-Token` header verification on `/auth/refresh` and `/auth/logout`.
- **Per-User Isolation**: Every repository query, listing, mutation, and delete enforces `owner_id` scoping to prevent IDOR across projects, documents, pipelines, queries, traces, experiments, evaluations, security suites, and jobs.
- **Upload Validation**: Extension + `python-magic` MIME validation, bounded reads (`max_upload_bytes + 1`), rejection of path-traversal/null-byte filenames (`..`, `/`, `\`, `\x00`, `%00`), UUID-based stored filenames, and PDF page/character caps (`MAX_PDF_PAGES = 500`, `MAX_EXTRACTED_CHARS = 5_000_000`).
- **NoSQL & Regex Injection Protection**: Pydantic schema validation blocks `$`-operator dict payloads, and trace search filters escape `q` and `provider` with `re.escape()` before `$regex` queries.

## Testing & Quality Gates

```bash
# Backend
cd server
make lint
make test
make e2e

# Frontend
cd client
npx tsc --noEmit
npm run lint
npm run build
```
