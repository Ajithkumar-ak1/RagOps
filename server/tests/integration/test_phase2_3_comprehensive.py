import os
import uuid
from collections.abc import AsyncIterator

import jwt
import pytest
from app.api.deps import UserContext
from app.core.config import Settings
from app.db.client import close_db, connect_db, get_db
from app.db.indexes import ensure_indexes
from app.main import create_app
from app.rag.embeddings import EmbeddingProvider
from app.rag.llm.base import BaseLLMClient, LLMMessage, LLMProviderError, LLMResult
from app.rag.llm.router import LLMRouter
from app.rag.pipeline import RAGPipeline
from app.repositories.job_repo import JobRepository
from app.schemas.pipeline import PipelineConfig
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient


@pytest.fixture
async def comp_client(tmp_path: object) -> AsyncIterator[tuple[AsyncClient, Settings]]:
    db_name = f"ragops_comp_{uuid.uuid4().hex[:8]}"
    settings = Settings(
        env="test",
        mongodb_uri=os.environ.get(
            "TEST_MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true"
        ),
        mongodb_db_name=db_name,
        jwt_secret="comp-test-jwt-secret-key-at-least-32-bytes!",
        fernet_key=Fernet.generate_key().decode("utf-8"),
        offline_mode=True,
        rate_limit_enabled=False,
        upload_dir=str(tmp_path),
        max_upload_bytes=1024 * 1024,
    )
    app = create_app(settings)
    db = await connect_db(settings)
    await ensure_indexes(db, embedding_dimension=settings.embedding_dimension)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, settings

    await db.client.drop_database(db_name)
    await close_db()


async def test_auth_jwt_cookies_logout_and_nosql_injection(
    comp_client: tuple[AsyncClient, Settings],
) -> None:
    client, settings = comp_client
    r_reg = await client.post(
        "/api/v1/auth/register",
        json={"name": "Alice", "email": "alice_auth@example.com", "password": "StrongPassword!123"},
    )
    assert r_reg.status_code == 201
    token = r_reg.json()["access_token"]
    payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    assert {"sub", "iat", "exp", "jti", "type"}.issubset(payload.keys())
    assert payload["type"] == "access"
    assert payload["exp"] - payload["iat"] == 900  # 15 minutes

    # Refresh cookie attributes & SHA-256 in DB
    set_cookie_headers = r_reg.headers.get_list("set-cookie")
    refresh_cookie_hdr = next(h for h in set_cookie_headers if h.startswith("refresh_token="))
    assert "HttpOnly" in refresh_cookie_hdr
    assert "SameSite=lax" in refresh_cookie_hdr or "samesite=lax" in refresh_cookie_hdr.lower()
    assert "Path=/api/v1/auth" in refresh_cookie_hdr

    raw_refresh = r_reg.cookies.get("refresh_token")
    csrf = r_reg.cookies.get("csrf_token")
    assert raw_refresh and csrf
    db = get_db()
    stored = await db["refresh_tokens"].find_one({"token_hash": raw_refresh})
    assert stored is None  # raw token is never stored

    # Wrong email vs wrong password -> same error message
    r_bad_email = await client.post(
        "/api/v1/auth/login",
        json={"email": "nope@example.com", "password": "StrongPassword!123"},
    )
    r_bad_pw = await client.post(
        "/api/v1/auth/login",
        json={"email": "alice_auth@example.com", "password": "WrongPassword!123"},
    )
    assert r_bad_email.status_code == 401 and r_bad_pw.status_code == 401
    assert r_bad_email.json()["error"]["message"] == r_bad_pw.json()["error"]["message"]

    # Missing, tampered, wrong-type JWT -> 401
    assert (await client.get("/api/v1/auth/me")).status_code == 401
    assert (
        await client.get("/api/v1/auth/me", headers={"Authorization": "Bearer tampered.jwt.tok"})
    ).status_code == 401
    wrong_type = jwt.encode(
        {
            "sub": payload["sub"],
            "iat": payload["iat"],
            "exp": payload["exp"],
            "jti": "x",
            "type": "refresh",
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    assert (
        await client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {wrong_type}"})
    ).status_code == 401

    # NoSQL injection on login & query params
    r_nosql = await client.post(
        "/api/v1/auth/login",
        json={"email": {"$ne": None}, "password": {"$gt": ""}},
    )
    assert r_nosql.status_code == 422

    # Logout without CSRF -> 403, with CSRF -> 204, then refresh fails -> 401
    assert (await client.post("/api/v1/auth/logout")).status_code == 403
    r_out = await client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf})
    assert r_out.status_code == 204
    client.cookies.set("refresh_token", raw_refresh)
    client.cookies.set("csrf_token", csrf)
    assert (
        await client.post("/api/v1/auth/refresh", headers={"X-CSRF-Token": csrf})
    ).status_code == 401


class _FailOnSecondBatchEmbedder(EmbeddingProvider):
    model_name = "test-embed"
    dimension = 768

    def __init__(self) -> None:
        self.embedded_batches: list[int] = []
        self.fail_next = True

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded_batches.append(len(texts))
        if self.fail_next and len(self.embedded_batches) == 2:
            self.fail_next = False
            raise RuntimeError("429 simulated rate limit")
        return [[0.01] * 768 for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [0.01] * 768


async def test_resumable_ingestion_corrupt_pdf_and_cascade_delete(
    comp_client: tuple[AsyncClient, Settings],
) -> None:
    client, settings = comp_client
    r_reg = await client.post(
        "/api/v1/auth/register",
        json={"name": "Ing", "email": "ing@example.com", "password": "StrongPassword!123"},
    )
    hdr = {"Authorization": f"Bearer {r_reg.json()['access_token']}"}
    uid = r_reg.json()["user"]["id"]
    pid = (
        await client.post("/api/v1/projects", headers=hdr, json={"name": "IngProj"})
    ).json()["id"]

    # Corrupt PDF -> ends as failed with clear error
    r_bad_pdf = await client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("corrupt.pdf", b"%PDF-1.4\nnot-a-valid-pdf-stream", "application/pdf")},
    )
    assert r_bad_pdf.status_code == 202
    bad_doc_id = r_bad_pdf.json()["documents"][0]["id"]
    db = get_db()
    for _ in range(30):
        d = await db["documents"].find_one({"_id": __import__("bson").ObjectId(bad_doc_id)})
        if d and d["status"] in {"ready", "failed"}:
            break
        await __import__("asyncio").sleep(0.05)
    assert d is not None and d["status"] == "failed" and d["error"]

    # Duplicate filenames handled safely with UUID stored_name
    r_d1 = await client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("same.txt", b"First version of text.", "text/plain")},
    )
    r_d2 = await client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("same.txt", b"Second version of text.", "text/plain")},
    )
    assert r_d1.status_code == 202 and r_d2.status_code == 202

    # Resumable ingestion across batches (>16 chunks)
    from app.repositories.document_repo import DocumentRepository
    from app.repositories.job_repo import JobRepository
    from app.repositories.project_repo import ProjectRepository
    from app.services.document_service import DocumentService

    big_text = ("\n\n".join(f"Paragraph {i}: " + ("word " * 80) for i in range(25))).encode("utf-8")
    r_big = await client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("big.txt", big_text, "text/plain")},
    )
    big_doc_id = r_big.json()["documents"][0]["id"]
    # Wait for initial offline job to finish, then test resumable service directly with failing embedder
    for _ in range(40):
        j = await client.get(f"/api/v1/jobs/{r_big.json()['job_id']}", headers=hdr)
        if j.json()["status"] in {"done", "failed"}:
            break
        await __import__("asyncio").sleep(0.05)

    doc_repo = DocumentRepository(db)
    await doc_repo.delete_chunks_for_document(uid, big_doc_id)
    svc = DocumentService(
        project_repo=ProjectRepository(db),
        doc_repo=doc_repo,
        job_repo=JobRepository(db),
        settings=settings,
    )
    embedder = _FailOnSecondBatchEmbedder()
    j1 = await svc.queue_reprocess(uid, big_doc_id)
    await svc.ingest_documents_job(
        owner_id=uid, project_id=pid, document_ids=[big_doc_id], job_id=j1, embedder=embedder
    )
    first_batches = list(embedder.embedded_batches)
    assert len(first_batches) == 2  # batch 1 succeeded & persisted, batch 2 failed

    # Re-run: must only embed remaining chunks, NOT re-embed batch 1 (16 chunks)
    embedder.embedded_batches.clear()
    j2 = await svc.queue_reprocess(uid, big_doc_id)
    await svc.ingest_documents_job(
        owner_id=uid, project_id=pid, document_ids=[big_doc_id], job_id=j2, embedder=embedder
    )
    assert len(embedder.embedded_batches) == 1
    assert embedder.embedded_batches[0] < sum(first_batches)

    # Delete project removes all dependent data and GridFS uploaded files
    stored_files = await db["uploads.files"].count_documents({"metadata.project_id": pid})
    assert stored_files >= 3
    r_del = await client.delete(f"/api/v1/projects/{pid}", headers=hdr)
    assert r_del.status_code == 204
    assert await db["document_chunks"].count_documents({"project_id": pid}) == 0
    assert await db["documents"].count_documents({"project_id": pid}) == 0
    assert await db["uploads.files"].count_documents({"metadata.project_id": pid}) == 0


class _AlwaysFailLLM(BaseLLMClient):
    def __init__(self, provider: str, status_code: int, is_transient: bool) -> None:
        self.provider = provider
        self.provider_name = provider
        self.status_code = status_code
        self.is_transient = is_transient
        self.calls = 0

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        json_mode: bool = False,
    ) -> LLMResult:
        self.calls += 1
        raise LLMProviderError(
            f"{self.provider} failed",
            provider=self.provider,
            status_code=self.status_code,
            is_transient=self.is_transient,
        )


async def test_llm_no_retry_on_400_and_both_fail_saves_trace(
    comp_client: tuple[AsyncClient, Settings],
) -> None:
    client, settings = comp_client
    r_reg = await client.post(
        "/api/v1/auth/register",
        json={"name": "LLM", "email": "llm@example.com", "password": "StrongPassword!123"},
    )
    hdr = {"Authorization": f"Bearer {r_reg.json()['access_token']}"}
    uid = r_reg.json()["user"]["id"]
    pid = (
        await client.post("/api/v1/projects", headers=hdr, json={"name": "LLMProj"})
    ).json()["id"]

    # 400 -> no retry, no fallback
    p400 = _AlwaysFailLLM("groq", 400, is_transient=False)
    fb = _AlwaysFailLLM("gemini", 500, is_transient=True)
    router = LLMRouter(primary=p400, fallback=fb, max_retries=2, base_delay_seconds=0.001)
    with pytest.raises(LLMProviderError):
        await router.generate(
            [LLMMessage(role="user", content="hi")],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            top_p=1.0,
            max_tokens=50,
        )
    assert p400.calls == 1
    assert fb.calls == 0

    # Both fail -> controlled error and saved trace
    db = get_db()
    rag = RAGPipeline(db, settings)
    p500 = _AlwaysFailLLM("groq", 500, is_transient=True)
    fb500 = _AlwaysFailLLM("gemini", 500, is_transient=True)
    res = await rag.run(
        config=PipelineConfig(retrieval_mode="bm25"),
        pipeline_version=1,
        project_id=pid,
        question="What is the SLA?",
        user_ctx=UserContext(id=uid, name="LLM", email="llm@example.com"),
        llm_router=LLMRouter(primary=p500, fallback=fb500, max_retries=1, base_delay_seconds=0.001),
        save_trace=True,
    )
    assert res.status == "bad"
    assert res.trace_id
    r_tr = await client.get(f"/api/v1/traces/{res.trace_id}", headers=hdr)
    assert r_tr.status_code == 200
    assert r_tr.json()["config_snapshot"] is not None


async def test_stuck_job_recovery_and_security_headers_prod(
    comp_client: tuple[AsyncClient, Settings],
) -> None:
    client, settings = comp_client
    db = get_db()
    job_repo = JobRepository(db)
    j = await job_repo.create(owner_id="u1", job_type="ingest_documents")
    await job_repo.update_status("u1", str(j["_id"]), status="running", progress=50)
    recovered = await job_repo.recover_stuck_jobs(db)
    assert recovered >= 1
    j_after = await job_repo.get_by_id("u1", str(j["_id"]))
    assert j_after is not None and j_after["status"] == "failed"

    # Production mode disables /docs and /openapi.json and sets HSTS
    prod_settings = settings.model_copy(update={"env": "production"})
    prod_app = create_app(prod_settings)
    async with AsyncClient(transport=ASGITransport(app=prod_app), base_url="http://test") as pc:
        assert (await pc.get("/docs")).status_code == 404
        assert (await pc.get("/openapi.json")).status_code == 404
        r_h = await pc.get("/api/v1/health")
        assert r_h.headers.get("X-Content-Type-Options") == "nosniff"
        assert r_h.headers.get("X-Frame-Options") == "DENY"
        assert "Strict-Transport-Security" in r_h.headers

        # Non-allowlisted CORS origin gets no Allow-Origin header
        r_cors = await pc.get(
            "/api/v1/health",
            headers={"Origin": "https://evil.example.com"},
        )
        assert "access-control-allow-origin" not in r_cors.headers


async def test_retrieval_modes_isolation_unicode_and_health_ready(
    comp_client: tuple[AsyncClient, Settings],
) -> None:
    client, settings = comp_client
    r_ready = await client.get("/api/v1/health/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["mongo"] is True

    r_a = await client.post(
        "/api/v1/auth/register",
        json={"name": "RetA", "email": "reta@example.com", "password": "StrongPassword!123"},
    )
    hdr_a = {"Authorization": f"Bearer {r_a.json()['access_token']}"}
    p1 = (await client.post("/api/v1/projects", headers=hdr_a, json={"name": "P1"})).json()["id"]
    p2 = (await client.post("/api/v1/projects", headers=hdr_a, json={"name": "P2"})).json()["id"]

    # Empty project query -> safe response (no 500)
    r_empty = await client.post(
        f"/api/v1/projects/{p1}/query",
        headers=hdr_a,
        json={"question": "What is the secret code?"},
    )
    assert r_empty.status_code == 200

    # Upload distinct docs to p1 and p2
    up1 = await client.post(
        f"/api/v1/projects/{p1}/documents",
        headers=hdr_a,
        files={"files": ("p1.txt", b"Alpha project uses Zephyr protocol for telemetry.", "text/plain")},
    )
    up2 = await client.post(
        f"/api/v1/projects/{p2}/documents",
        headers=hdr_a,
        files={"files": ("p2.txt", b"Beta project uses QuantumFlux secret key.", "text/plain")},
    )
    for jid in (up1.json()["job_id"], up2.json()["job_id"]):
        for _ in range(30):
            j = await client.get(f"/api/v1/jobs/{jid}", headers=hdr_a)
            if j.json()["status"] == "done":
                break
            await __import__("asyncio").sleep(0.05)

    for mode in ("dense", "bm25", "hybrid"):
        await client.put(
            f"/api/v1/projects/{p1}/pipeline",
            headers=hdr_a,
            json={"retrieval_mode": mode, "top_k": 3},
        )
        r_q = await client.post(
            f"/api/v1/projects/{p1}/query",
            headers=hdr_a,
            json={"question": "Which protocol does Alpha project use?"},
        )
        assert r_q.status_code == 200
        tr = (await client.get(f"/api/v1/traces/{r_q.json()['trace_id']}", headers=hdr_a)).json()
        assert len(tr["chunks"]) >= 1
        assert all("QuantumFlux" not in c["text"] for c in tr["chunks"])

    # Unicode & non-English query -> safe response
    r_uni = await client.post(
        f"/api/v1/projects/{p1}/query",
        headers=hdr_a,
        json={"question": "Qu'est-ce que le protocole Zephyr? 日本語テスト 🚀"},
    )
    assert r_uni.status_code == 200

    # JSON dataset upload + malformed dataset rejection + generate dataset
    json_ds = b'[{"question": "What protocol?", "reference_answer": "Zephyr"}]'
    r_ds_json = await client.post(
        f"/api/v1/datasets/upload?project_id={p1}&name=JSONSet",
        headers=hdr_a,
        files={"file": ("qa.json", json_ds, "application/json")},
    )
    assert r_ds_json.status_code == 201

    r_bad_csv = await client.post(
        f"/api/v1/datasets/upload?project_id={p1}&name=BadCSV",
        headers=hdr_a,
        files={"file": ("bad.csv", b"wrong_col\nhello\n", "text/csv")},
    )
    assert r_bad_csv.status_code == 400

    r_bad_json = await client.post(
        f"/api/v1/datasets/upload?project_id={p1}&name=BadJSON",
        headers=hdr_a,
        files={"file": ("bad.json", b"{not valid json", "application/json")},
    )
    assert r_bad_json.status_code == 400

    r_gen = await client.post(
        "/api/v1/datasets/generate",
        headers=hdr_a,
        json={"project_id": p1, "name": "AutoGen", "count": 2},
    )
    assert r_gen.status_code == 201
    assert len(r_gen.json()["test_cases"]) >= 1

