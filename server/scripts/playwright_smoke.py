import os
import re
import sys

from playwright.sync_api import sync_playwright

FRONTEND_URL = os.environ.get("FRONTEND_URL", "http://localhost:3000")
DEMO_EMAIL = os.environ.get("DEMO_USER_EMAIL", "demo@ragops.dev")
DEMO_PASSWORD = os.environ.get("DEMO_USER_PASSWORD", "RagOpsDemo!2026#")


def run_smoke() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        # 1. Login
        page.goto(f"{FRONTEND_URL}/login", wait_until="networkidle")
        page.fill('input[name="email"]', DEMO_EMAIL)
        page.fill('input[name="password"]', DEMO_PASSWORD)
        page.click('button[type="submit"], button.btn.a')
        page.wait_for_url("**/overview", timeout=15000)

        # 2. Overview
        page.wait_for_selector("text=Welcome,", timeout=10000)

        # 3. Session restore on reload
        page.reload(wait_until="networkidle")
        page.wait_for_selector("text=Welcome,", timeout=10000)

        # 4. Projects
        page.click('a[href="/projects"]')
        page.wait_for_selector("text=Enterprise Docs", timeout=10000)
        page.click("text=Enterprise Docs")
        page.wait_for_selector("text=Playground", timeout=10000)

        # 5. Ask in playground
        page.fill('input[aria-label="Question"]', "What is the refund policy?")
        page.click("button:has-text('Ask')")
        page.wait_for_selector("text=Open trace", timeout=15000)

        # 6. Traces, Experiments, Evaluations, Security, Settings
        for path, marker in [
            ("/traces", "Traces"),
            ("/experiments", "Experiments"),
            ("/evaluations", "Evaluations"),
            ("/security", "Security"),
            ("/settings", "Settings"),
        ]:
            page.click(f'a[href="{path}"]')
            page.wait_for_selector(f"h1:has-text('{marker}')", timeout=10000)

        # 7. Sign out
        page.click("aside button:has-text('Sign out')")
        page.locator("button:has-text('Sign out')").last.click()
        page.wait_for_url(
            re.compile(rf"^{re.escape(FRONTEND_URL)}(/|/login)$"),
            timeout=10000,
        )
        browser.close()
        print("Playwright UI smoke test PASSED.")


if __name__ == "__main__":
    try:
        run_smoke()
    except Exception as exc:
        print(f"Playwright UI smoke test FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
