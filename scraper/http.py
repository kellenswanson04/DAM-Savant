"""Polite HTTP client with on-disk HTML cache, robots checks, and retries."""

from __future__ import annotations

import random
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
import urllib3

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "cache" / "html"


class FetchError(RuntimeError):
    """Raised when a page cannot be retrieved after retries."""


class PoliteClient:
    """Fetch pages with cache, robots.txt, jittered delay, and host-serial requests."""

    def __init__(
        self,
        *,
        cache_dir: Path = CACHE_DIR,
        refresh: bool = False,
        timeout: int = 30,
        min_delay: float = 1.0,
        max_delay: float = 2.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh
        self.timeout = timeout
        self.min_delay = min_delay
        self.max_delay = max_delay
        self._last_host_at: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser | None] = {}
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def cache_path(self, trackman_code: str, page: str) -> Path:
        safe_page = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in page)
        return self.cache_dir / f"{trackman_code}_{safe_page}.html"

    def read_cache(self, trackman_code: str, page: str) -> str | None:
        path = self.cache_path(trackman_code, page)
        if path.exists() and not self.refresh:
            return path.read_text(encoding="utf-8", errors="replace")
        return None

    def write_cache(self, trackman_code: str, page: str, html: str) -> None:
        self.cache_path(trackman_code, page).write_text(html, encoding="utf-8", errors="replace")

    def allowed(self, url: str) -> bool:
        """Return False only when robots.txt explicitly disallows the URL."""
        host = urlparse(url).netloc
        if host not in self._robots:
            parser = RobotFileParser()
            robots_url = f"{urlparse(url).scheme}://{host}/robots.txt"
            try:
                self._respect_delay(host)
                response = self.session.get(robots_url, timeout=self.timeout)
                if response.status_code >= 400:
                    self._robots[host] = None
                else:
                    parser.parse(response.text.splitlines())
                    self._robots[host] = parser
            except requests.RequestException:
                self._robots[host] = None
        parser = self._robots[host]
        if parser is None:
            return True
        try:
            return bool(parser.can_fetch(USER_AGENT, url))
        except Exception:
            return True

    def fetch(self, url: str, *, trackman_code: str, page: str) -> str:
        """Return HTML for ``url``, using cache unless refresh is set."""
        cached = self.read_cache(trackman_code, page)
        if cached is not None and len(cached.strip()) >= 200:
            return cached
        if cached is not None and len(cached.strip()) < 200 and not self.refresh:
            # A previous empty body is not usable; fetch again.
            pass
        if not self.allowed(url):
            raise FetchError(f"robots.txt disallows {url}")
        html = self._get_with_retries(url)
        self.write_cache(trackman_code, page, html)
        return html

    def _respect_delay(self, host: str) -> None:
        last = self._last_host_at.get(host)
        if last is not None:
            wait = random.uniform(self.min_delay, self.max_delay) - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last_host_at[host] = time.monotonic()

    def _get_with_retries(self, url: str, retries: int = 4) -> str:
        host = urlparse(url).netloc
        last_error: BaseException | None = None
        for attempt in range(retries):
            self._respect_delay(host)
            try:
                response = self.session.get(url, timeout=self.timeout, allow_redirects=True)
                if response.status_code in {429, 500, 502, 503, 504}:
                    time.sleep(min(8.0, 1.5 * (2**attempt)))
                    last_error = FetchError(f"HTTP {response.status_code} for {url}")
                    continue
                response.raise_for_status()
                response.encoding = response.apparent_encoding or response.encoding
                html = response.text or ""
                if len(html.strip()) < 200:
                    last_error = FetchError(f"Empty response from {url}")
                    time.sleep(min(8.0, 1.5 * (2**attempt)))
                    continue
                return html
            except requests.exceptions.SSLError:
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                try:
                    response = self.session.get(
                        url, timeout=self.timeout, verify=False, allow_redirects=True
                    )
                    response.raise_for_status()
                    return response.text
                except requests.RequestException as err:
                    last_error = err
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as err:
                last_error = err
                time.sleep(min(8.0, 1.5 * (2**attempt)))
            except requests.RequestException as err:
                last_error = err
                break
        raise FetchError(f"Failed to fetch {url}: {last_error}")
