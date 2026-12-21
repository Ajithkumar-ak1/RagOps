import asyncio
import os
import uuid
from collections.abc import AsyncIterator

import pytest
from app.core.config import Settings
from app.db.client import close_db, connect_db
from app.db.indexes import ensure_indexes
from app.main import create_app
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient


@pytest.fixture
async def api_client(tmp_path: object) -> AsyncIterator[AsyncClient]:
    db_name = f"ragops_test_{uuid.uuid4().hex[:8]}"
    settings = Settings(
        env="test",
        mongodb_uri=os.environ.get(
            "TEST_MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true"
        ),
        mongodb_db_name=db_name,
        jwt_secret="integration-test-jwt-secret-key-32-bytes",
        fernet_key=Fernet.generate_key().decode("utf-8"),
        offline_mode=True,
        rate_limit_enabled=False,
        upload_dir=str(tmp_path),
    )
    app = create_app(settings)
    db = await connect_db(settings)
    await ensure_indexes(db, embedding_dimension=settings.embedding_dimension)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    await db.client.drop_database(db_name)
    await close_db()


async def _wait_for_job(client: AsyncClient, headers: dict[str, str], job_id: str) -> dict:  # type: ignore[type-arg]
    for _ in range(40):
        resp = await client.get(f"/api/v1/jobs/{job_id}", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"done", "failed"}:
            return dict(data)
        await asyncio.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not finish in time")


async def test_full_end_to_end_api_flows(api_client: AsyncClient) -> None:
    # 1. Health
    r_live = await api_client.get("/api/v1/health")
    assert r_live.status_code == 200

    # 2. Register & Auth
    r_reg = await api_client.post(
        "/api/v1/auth/register",
        json={"name": "Alice", "email": "alice@example.com", "password": "StrongPassword!123"},
    )
    assert r_reg.status_code == 201
    token = r_reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    r_me = await api_client.get("/api/v1/auth/me", headers=headers)
    assert r_me.status_code == 200
    assert r_me.json()["email"] == "alice@example.com"

    # 3. Project CRUD & Pipeline versioning
    r_proj = await api_client.post(
        "/api/v1/projects", headers=headers, json={"name": "Enterprise Docs"}
    )
    assert r_proj.status_code == 201
    pid = r_proj.json()["id"]

    r_pipe = await api_client.put(
        f"/api/v1/projects/{pid}/pipeline",
        headers=headers,
        json={"retrieval_mode": "bm25", "chunk_size": 512, "chunk_overlap": 64, "top_k": 5},
    )
    assert r_pipe.status_code == 200
    assert r_pipe.json()["version"] == 2

    r_vers = await api_client.get(f"/api/v1/projects/{pid}/pipeline/versions", headers=headers)
    assert r_vers.status_code == 200
    assert r_vers.json()["total"] == 2

    # 4. Upload document & wait for ingestion job
    doc_bytes = (
        b"# Refund Policy\n\n"
        b"Customers may request a full refund within 30 calendar days of purchase. "
        b"Refunds are issued to the original payment method within 5 to 7 business days.\n"
    )
    r_up = await api_client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=headers,
        files={"files": ("refund-policy.md", doc_bytes, "text/markdown")},
    )
    assert r_up.status_code == 202
    job_id = r_up.json()["job_id"]
    job = await _wait_for_job(api_client, headers, job_id)
    assert job["status"] == "done"

    r_docs = await api_client.get(f"/api/v1/projects/{pid}/documents", headers=headers)
    assert r_docs.status_code == 200
    assert r_docs.json()["items"][0]["status"] == "ready"
    doc_id = r_docs.json()["items"][0]["id"]

    # 5. Query & Traces
    r_q = await api_client.post(
        f"/api/v1/projects/{pid}/query",
        headers=headers,
        json={"question": "What is the refund policy?"},
    )
    assert r_q.status_code == 200
    q_data = r_q.json()
    assert q_data["trace_id"]
    assert len(q_data["citations"]) >= 1

    r_tr = await api_client.get(f"/api/v1/traces/{q_data['trace_id']}", headers=headers)
    assert r_tr.status_code == 200
    assert len(r_tr.json()["stages"]) == 7

    # 6. Experiments & Sweep
    r_sweep = await api_client.post(
        "/api/v1/experiments/sweep",
        headers=headers,
        json={"project_id": pid, "chunk_sizes": [256, 512], "retrieval_modes": ["bm25"], "top_ks": [3]},
    )
    assert r_sweep.status_code == 202
    sweep_job = await _wait_for_job(api_client, headers, r_sweep.json()["job_id"])
    assert sweep_job["status"] == "done"
    exp_ids = [e["id"] for e in r_sweep.json()["experiments"]]

    r_cmp = await api_client.get(
        f"/api/v1/experiments/compare?ids={','.join(exp_ids)}", headers=headers
    )
    assert r_cmp.status_code == 200
    assert len(r_cmp.json()) == 2

    # 7. Dataset & Evaluation & Baseline
    r_ds = await api_client.post(
        "/api/v1/datasets",
        headers=headers,
        json={
            "project_id": pid,
            "name": "Refund QA",
            "test_cases": [
                {
                    "question": "How many days for a refund?",
                    "reference_answer": "Within 30 calendar days of purchase.",
                }
            ],
        },
    )
    assert r_ds.status_code == 201
    ds_id = r_ds.json()["id"]

    r_ev1 = await api_client.post(
        "/api/v1/evaluations/run",
        headers=headers,
        json={"project_id": pid, "dataset_id": ds_id},
    )
    assert r_ev1.status_code == 202
    ev1_id = r_ev1.json()["evaluation"]["id"]
    await _wait_for_job(api_client, headers, r_ev1.json()["job_id"])

    r_base = await api_client.post(f"/api/v1/evaluations/{ev1_id}/baseline", headers=headers)
    assert r_base.status_code == 200
    assert r_base.json()["is_baseline"] is True

    r_ev2 = await api_client.post(
        "/api/v1/evaluations/run",
        headers=headers,
        json={"project_id": pid, "dataset_id": ds_id},
    )
    assert r_ev2.status_code == 202
    ev2_id = r_ev2.json()["evaluation"]["id"]
    await _wait_for_job(api_client, headers, r_ev2.json()["job_id"])

    r_ev2_get = await api_client.get(f"/api/v1/evaluations/{ev2_id}", headers=headers)
    assert r_ev2_get.status_code == 200
    assert r_ev2_get.json()["comparison_status"] in {"passed", "regressed"}

    # 8. Security suite
    r_sec = await api_client.post(
        "/api/v1/security/run", headers=headers, json={"project_id": pid}
    )
    assert r_sec.status_code == 202
    await _wait_for_job(api_client, headers, r_sec.json()["job_id"])
    rep_id = r_sec.json()["report"]["id"]

    r_rep = await api_client.get(f"/api/v1/security/reports/{rep_id}", headers=headers)
    assert r_rep.status_code == 200
    assert r_rep.json()["total_tests"] >= 20

    # 9. Settings & encrypted provider keys
    r_keys = await api_client.put(
        "/api/v1/settings/provider-keys",
        headers=headers,
        json={"groq_api_key": "gsk_test_secret_9876"},
    )
    assert r_keys.status_code == 200
    assert r_keys.json()["has_groq_key"] is True
    assert r_keys.json()["groq_key_last4"] == "9876"
    assert "gsk_test_secret_9876" not in r_keys.text

    # 10. Cleanup document
    r_del = await api_client.delete(f"/api/v1/documents/{doc_id}", headers=headers)
    assert r_del.status_code == 204
