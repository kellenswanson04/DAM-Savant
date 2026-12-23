"""Optional Playwright fallback for roster pages that render only in a browser.

Playwright is not required for the HTTP path. Browser binaries are installed
only after the user approves ``playwright install chromium``.
"""

from __future__ import annotations

from pathlib import Path


def playwright_available() -> bool:
    """Return True when the Playwright package can be imported."""
    try:
        import playwright  # noqa: F401
    except ImportError:
        return False
    return True


def render_html(url: str, *, timeout_ms: int = 30000) -> str:
    """Render ``url`` with headless Chromium and return the page HTML."""
    if not playwright_available():
        raise RuntimeError(
            "Playwright is not installed. Install the package and, after approval, "
            "run: playwright install chromium"
        )
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        page.wait_for_timeout(1500)
        html = page.content()
        browser.close()
        return html


def render_to_cache(url: str, cache_path: Path) -> str:
    """Render a page and write the HTML to ``cache_path``."""
    html = render_html(url)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(html, encoding="utf-8", errors="replace")
    return html
