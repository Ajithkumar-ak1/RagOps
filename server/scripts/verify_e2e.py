import argparse
import os
import sys
import time

import httpx

DEFAULT_API_URL = os.environ.get("API_URL", "http://localhost:8000/api/v1")
DEMO_EMAIL = os.environ.get("DEMO_USER_EMAIL", "demo@ragops.dev")
DEMO_PASSWORD = os.environ.get("DEMO_USER_PASSWORD", "RagOpsDemo!2026#")


def wait_for_job(client: httpx.Client, headers: dict[str, str], job_id: str) -> None:
    for _ in range(60):
        r = client.get(f"/jobs/{job_id}", headers=headers)
        r.raise_for_status()
        data = r.json()
        if data["status"] == "done":
            return
        if data["status"] == "failed":
            raise RuntimeError(f"Job {job_id} failed: {data.get('error')}")
        time.sleep(0.5)
    raise TimeoutError(f"Job {job_id} timed out")


def verify(base_url: str) -> None:
    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        # 1. Health
        r = client.get("/health")
        r.raise_for_status()
        assert r.json()["status"] == "ok"

        # 2. Login as demo user
        r = client.post("/auth/login", json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD})
        r.raise_for_status()
        token = r.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 3. Refresh token rotation with CSRF
        csrf = client.cookies.get("csrf_token")
        assert csrf, "Missing csrf_token cookie"
        r_ref = client.post("/auth/refresh", headers={"X-CSRF-Token": csrf})
        r_ref.raise_for_status()
        headers = {"Authorization": f"Bearer {r_ref.json()['access_token']}"}

        # 4. Projects & Documents
        projs = client.get("/projects", headers=headers).json()["items"]
        assert len(projs) >= 2, f"Expected >=2 seeded projects, got {len(projs)}"
        ent = next(p for p in projs if p["name"] == "Enterprise Docs")
        docs = client.get(f"/projects/{ent['id']}/documents", headers=headers).json()["items"]
        assert all(d["status"] == "ready" for d in docs)

        # 5. Query + Trace
        q_resp = client.post(
            f"/projects/{ent['id']}/query",
            headers=headers,
            json={"question": "What is the standard refund window?"},
        )
        q_resp.raise_for_status()
        q_data = q_resp.json()
        assert q_data["trace_id"]
        trace = client.get(f"/traces/{q_data['trace_id']}", headers=headers).json()
        assert len(trace["stages"]) == 7

        # 6. Experiments & Sweep
        exps = client.get("/experiments", headers=headers).json()["items"]
        assert len(exps) >= 3

        # 7. Evaluations & Baseline
        evals = client.get("/evaluations", headers=headers).json()["items"]
        assert len(evals) >= 2
        assert any(e["is_baseline"] for e in evals)

        # 8. Security Reports
        reps = client.get("/security/reports", headers=headers).json()["items"]
        assert len(reps) >= 1

        # 9. Settings
        st = client.get("/settings", headers=headers).json()
        assert "pii_masking" in st

        print("HTTP E2E verification PASSED.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    args = parser.parse_args()
    try:
        verify(args.api_url)
    except Exception as exc:
        print(f"HTTP E2E verification FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
