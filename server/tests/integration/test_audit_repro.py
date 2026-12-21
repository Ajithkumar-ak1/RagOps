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
async def audit_client(tmp_path: object) -> AsyncIterator[AsyncClient]:
    db_name = f"ragops_audit_{uuid.uuid4().hex[:8]}"
    settings = Settings(
        env="test",
        mongodb_uri=os.environ.get(
            "TEST_MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true"
        ),
        mongodb_db_name=db_name,
        jwt_secret="audit-test-jwt-secret-key-at-least-32-bytes!",
        fernet_key=Fernet.generate_key().decode("utf-8"),
        offline_mode=True,
        rate_limit_enabled=False,
        upload_dir=str(tmp_path),
        max_upload_bytes=4096,
    )
    app = create_app(settings)
    db = await connect_db(settings)
    await ensure_indexes(db, embedding_dimension=settings.embedding_dimension)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client

    await db.client.drop_database(db_name)
    await close_db()


async def test_register_rejects_weak_password_and_hides_duplicate_email(
    audit_client: AsyncClient,
) -> None:
    # Weak password (10 identical chars, no complexity) must be rejected
    r_weak = await audit_client.post(
        "/api/v1/auth/register",
        json={"name": "Weak", "email": "weak@example.com", "password": "aaaaaaaaaa"},
    )
    assert r_weak.status_code == 422

    # Register valid user
    r_ok = await audit_client.post(
        "/api/v1/auth/register",
        json={"name": "Alice", "email": "dup@example.com", "password": "StrongPassword!123"},
    )
    assert r_ok.status_code == 201

    # Duplicate email must not leak "already exists"
    r_dup = await audit_client.post(
        "/api/v1/auth/register",
        json={"name": "Bob", "email": "dup@example.com", "password": "StrongPassword!123"},
    )
    assert r_dup.status_code in {400, 409}
    assert "already exists" not in r_dup.text.lower()


async def test_upload_rejects_path_traversal_and_null_byte_filenames(
    audit_client: AsyncClient,
) -> None:
    r_reg = await audit_client.post(
        "/api/v1/auth/register",
        json={"name": "Up", "email": "up@example.com", "password": "StrongPassword!123"},
    )
    hdr = {"Authorization": f"Bearer {r_reg.json()['access_token']}"}
    pid = (
        await audit_client.post("/api/v1/projects", headers=hdr, json={"name": "UpProj"})
    ).json()["id"]

    r_trav = await audit_client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("../../etc/passwd.txt", b"hello world", "text/plain")},
    )
    assert r_trav.status_code == 400

    r_null = await audit_client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("evil%00.txt", b"hello world", "text/plain")},
    )
    assert r_null.status_code == 400

    r_null_body = await audit_client.post(
        f"/api/v1/projects/{pid}/documents",
        headers=hdr,
        files={"files": ("evil.txt", b"hello\x00world", "text/plain")},
    )
    assert r_null_body.status_code == 400


async def test_dataset_upload_edit_and_delete(audit_client: AsyncClient) -> None:
    r_reg = await audit_client.post(
        "/api/v1/auth/register",
        json={"name": "Eval", "email": "eval@example.com", "password": "StrongPassword!123"},
    )
    hdr = {"Authorization": f"Bearer {r_reg.json()['access_token']}"}
    pid = (
        await audit_client.post("/api/v1/projects", headers=hdr, json={"name": "EvalProj"})
    ).json()["id"]

    csv_bytes = b"question,reference_answer\nWhat is SLA?,99.9% uptime\n"
    r_csv = await audit_client.post(
        f"/api/v1/datasets/upload?project_id={pid}&name=CSVSet",
        headers=hdr,
        files={"file": ("qa.csv", csv_bytes, "text/csv")},
    )
    assert r_csv.status_code == 201
    ds_id = r_csv.json()["id"]

    r_patch = await audit_client.patch(
        f"/api/v1/datasets/{ds_id}",
        headers=hdr,
        json={"name": "CSVSet Updated"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["name"] == "CSVSet Updated"

    r_del = await audit_client.delete(f"/api/v1/datasets/{ds_id}", headers=hdr)
    assert r_del.status_code == 204


async def test_trace_filter_regex_injection_safe(audit_client: AsyncClient) -> None:
    r_reg = await audit_client.post(
        "/api/v1/auth/register",
        json={"name": "Tr", "email": "tr@example.com", "password": "StrongPassword!123"},
    )
    hdr = {"Authorization": f"Bearer {r_reg.json()['access_token']}"}

    # Unescaped '[' would cause MongoDB regex error (500) if not escaped
    r_tr = await audit_client.get("/api/v1/traces?q=[invalid(regex", headers=hdr)
    assert r_tr.status_code == 200
    assert r_tr.json()["total"] == 0
