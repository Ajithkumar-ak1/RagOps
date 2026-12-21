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
async def sec_client(tmp_path: object) -> AsyncIterator[AsyncClient]:
    db_name = f"ragops_sec_{uuid.uuid4().hex[:8]}"
    settings = Settings(
        env="test",
        mongodb_uri=os.environ.get(
            "TEST_MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true"
        ),
        mongodb_db_name=db_name,
        jwt_secret="security-test-jwt-secret-key-32-bytes!",
        fernet_key=Fernet.generate_key().decode("utf-8"),
        offline_mode=True,
        rate_limit_enabled=False,
        upload_dir=str(tmp_path),
        max_upload_bytes=2048,
    )
    app = create_app(settings)
    db = await connect_db(settings)
    await ensure_indexes(db, embedding_dimension=settings.embedding_dimension)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    await db.client.drop_database(db_name)
    await close_db()


async def test_refresh_rotation_and_reuse_detection(sec_client: AsyncClient) -> None:
    r = await sec_client.post(
        "/api/v1/auth/register",
        json={"name": "UserA", "email": "usera@example.com", "password": "StrongPassword!123"},
    )
    assert r.status_code == 201
    old_refresh = r.cookies.get("refresh_token")
    csrf1 = r.cookies.get("csrf_token")
    assert old_refresh and csrf1

    # Missing CSRF -> 403
    r_nocsrf = await sec_client.post("/api/v1/auth/refresh")
    assert r_nocsrf.status_code == 403

    # Wrong CSRF -> 403
    r_badcsrf = await sec_client.post(
        "/api/v1/auth/refresh", headers={"X-CSRF-Token": "wrong-token"}
    )
    assert r_badcsrf.status_code == 403

    # Valid refresh rotates token
    r_ref = await sec_client.post(
        "/api/v1/auth/refresh", headers={"X-CSRF-Token": csrf1}
    )
    assert r_ref.status_code == 200
    new_refresh = r_ref.cookies.get("refresh_token")
    csrf2 = r_ref.cookies.get("csrf_token")
    assert new_refresh and new_refresh != old_refresh
    assert csrf2

    # Reuse of old_refresh -> 401 and revokes entire family
    sec_client.cookies.set("refresh_token", old_refresh)
    sec_client.cookies.set("csrf_token", csrf2)
    r_reuse = await sec_client.post(
        "/api/v1/auth/refresh", headers={"X-CSRF-Token": csrf2}
    )
    assert r_reuse.status_code == 401

    # Even new_refresh in the same family is now revoked -> 401
    sec_client.cookies.set("refresh_token", new_refresh)
    r_after = await sec_client.post(
        "/api/v1/auth/refresh", headers={"X-CSRF-Token": csrf2}
    )
    assert r_after.status_code == 401


async def test_idor_across_all_endpoints(sec_client: AsyncClient) -> None:
    r_a = await sec_client.post(
        "/api/v1/auth/register",
        json={"name": "Alice", "email": "alice_idor@example.com", "password": "StrongPassword!123"},
    )
    hdr_a = {"Authorization": f"Bearer {r_a.json()['access_token']}"}

    r_b = await sec_client.post(
        "/api/v1/auth/register",
        json={"name": "Bob", "email": "bob_idor@example.com", "password": "StrongPassword!123"},
    )
    hdr_b = {"Authorization": f"Bearer {r_b.json()['access_token']}"}

    # Alice creates project, doc, pipeline, query/trace, experiment, dataset, eval, security report
    pid = (
        await sec_client.post("/api/v1/projects", headers=hdr_a, json={"name": "Alice Proj"})
    ).json()["id"]

    up = await sec_client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr_a,
        files={"files": ("doc.txt", b"Refunds take 30 days.", "text/plain")},
    )
    doc_id = up.json()["documents"][0]["id"]
    job_id = up.json()["job_id"]

    trace_id = (
        await sec_client.post(
            f"/api/v1/projects/{pid}/query", headers=hdr_a, json={"question": "Refunds?"}
        )
    ).json()["trace_id"]

    exp_id = (
        await sec_client.post(
            "/api/v1/experiments", headers=hdr_a, json={"project_id": pid}
        )
    ).json()["experiments"][0]["id"]

    ds_id = (
        await sec_client.post(
            "/api/v1/datasets",
            headers=hdr_a,
            json={"project_id": pid, "name": "DS", "test_cases": [{"question": "Q1"}]},
        )
    ).json()["id"]

    ev_id = (
        await sec_client.post(
            "/api/v1/evaluations/run",
            headers=hdr_a,
            json={"project_id": pid, "dataset_id": ds_id},
        )
    ).json()["evaluation"]["id"]

    rep_id = (
        await sec_client.post("/api/v1/security/run", headers=hdr_a, json={"project_id": pid})
    ).json()["report"]["id"]

    # Bob tries to access/modify/delete every resource belonging to Alice -> all must return 404
    idor_checks = [
        ("GET", f"/api/v1/projects/{pid}", None),
        ("PATCH", f"/api/v1/projects/{pid}", {"name": "Hacked"}),
        ("DELETE", f"/api/v1/projects/{pid}", None),
        ("GET", f"/api/v1/projects/{pid}/pipeline", None),
        ("GET", f"/api/v1/projects/{pid}/documents", None),
        ("DELETE", f"/api/v1/documents/{doc_id}", None),
        ("POST", f"/api/v1/documents/{doc_id}/reprocess", None),
        ("POST", f"/api/v1/projects/{pid}/query", {"question": "Steal"}),
        ("GET", f"/api/v1/traces/{trace_id}", None),
        ("DELETE", f"/api/v1/traces/{trace_id}", None),
        ("DELETE", f"/api/v1/experiments/{exp_id}", None),
        ("GET", f"/api/v1/evaluations/{ev_id}", None),
        ("POST", f"/api/v1/evaluations/{ev_id}/baseline", None),
        ("DELETE", f"/api/v1/evaluations/{ev_id}", None),
        ("GET", f"/api/v1/security/reports/{rep_id}", None),
        ("GET", f"/api/v1/jobs/{job_id}", None),
    ]
    for method, path, payload in idor_checks:
        resp = await sec_client.request(method, path, headers=hdr_b, json=payload)
        assert resp.status_code == 404, f"Expected 404 for {method} {path}, got {resp.status_code}"


async def test_upload_rejects_disguised_exe_and_oversized(sec_client: AsyncClient) -> None:
    r_a = await sec_client.post(
        "/api/v1/auth/register",
        json={"name": "Alice", "email": "alice_up@example.com", "password": "StrongPassword!123"},
    )
    hdr = {"Authorization": f"Bearer {r_a.json()['access_token']}"}
    pid = (
        await sec_client.post("/api/v1/projects", headers=hdr, json={"name": "Upload Proj"})
    ).json()["id"]

    # Disguised EXE as .pdf
    r_exe = await sec_client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("malware.pdf", b"MZ\x90\x00\x03\x00\x00\x00", "application/pdf")},
    )
    assert r_exe.status_code == 400

    # Oversized (> 2048 bytes in sec_client)
    r_big = await sec_client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("big.txt", b"a" * 3000, "text/plain")},
    )
    assert r_big.status_code == 413


async def test_rate_limit_returns_429(tmp_path: object) -> None:
    db_name = f"ragops_rl_{uuid.uuid4().hex[:8]}"
    settings = Settings(
        env="test",
        mongodb_uri=os.environ.get(
            "TEST_MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true"
        ),
        mongodb_db_name=db_name,
        jwt_secret="rate-limit-test-jwt-secret-key-32-bytes!",
        fernet_key=Fernet.generate_key().decode("utf-8"),
        offline_mode=True,
        rate_limit_enabled=True,
        upload_dir=str(tmp_path),
    )
    app = create_app(settings)
    db = await connect_db(settings)
    await ensure_indexes(db, embedding_dimension=settings.embedding_dimension)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        statuses = []
        for _ in range(6):
            r = await client.post(
                "/api/v1/auth/login",
                json={"email": "nobody@example.com", "password": "SomePassword!123"},
            )
            statuses.append(r.status_code)
            if r.status_code == 429:
                assert "Retry-After" in r.headers
        assert 429 in statuses

    await db.client.drop_database(db_name)
    await close_db()
