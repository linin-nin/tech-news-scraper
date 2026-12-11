"""Polite HTTP client: timeouts, retries with backoff, per-host rate limiting, robots.txt."""

from __future__ import annotations

import logging
import random
import threading
import time
import urllib.robotparser
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}


class RobotsDisallowed(Exception):
    """Raised when robots.txt forbids fetching a URL."""


class HttpClient:
    def __init__(
        self,
        user_agent: str,
        timeout: float = 20.0,
        retries: int = 3,
        per_host_delay: float = 1.0,
        respect_robots: bool = True,
        transport: httpx.BaseTransport | None = None,
        backoff_base: float = 1.5,
    ) -> None:
        self.user_agent = user_agent
        self.retries = max(0, retries)
        self.per_host_delay = per_host_delay
        self.respect_robots = respect_robots
        self.backoff_base = backoff_base
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
            follow_redirects=True,
            headers={
                "User-Agent": user_agent,
                "Accept": "*/*",
                "Accept-Language": "en-US,en;q=0.8",
            },
            transport=transport,
        )
        self._host_locks: dict[str, threading.Lock] = {}
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._meta_lock = threading.Lock()

    # ------------------------------------------------------------------ utils
    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "HttpClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _host_lock(self, host: str) -> threading.Lock:
        with self._meta_lock:
            return self._host_locks.setdefault(host, threading.Lock())

    def _throttle(self, host: str) -> None:
        """Ensure at least `per_host_delay` seconds between requests to one host."""
        with self._host_lock(host):
            last = self._last_request.get(host, 0.0)
            wait = self.per_host_delay - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            self._last_request[host] = time.monotonic()

    # ----------------------------------------------------------------- robots
    def allowed_by_robots(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self._host_lock("robots:" + origin):
            if origin not in self._robots:
                self._robots[origin] = self._load_robots(origin)
        parser = self._robots[origin]
        if parser is None:  # robots.txt says nothing applies -> allowed
            return True
        return parser.can_fetch(self.user_agent, url)

    def _load_robots(self, origin: str) -> urllib.robotparser.RobotFileParser | None:
        robots_url = origin + "/robots.txt"
        parser = urllib.robotparser.RobotFileParser(robots_url)
        try:
            resp = self._request("GET", robots_url, max_retries=1)
        except httpx.HTTPError as exc:
            # RFC 9309: unreachable robots.txt -> assume full disallow.
            logger.warning("robots.txt unreachable for %s (%s); treating as disallowed", origin, exc)
            parser.disallow_all = True
            return parser
        if resp.status_code >= 500:
            parser.disallow_all = True
            return parser
        if resp.status_code >= 400:  # 4xx -> no restrictions
            return None
        parser.parse(resp.text.splitlines())
        return parser

    # --------------------------------------------------------------- requests
    def _request(self, method: str, url: str, max_retries: int | None = None, **kwargs) -> httpx.Response:
        host = urlsplit(url).netloc
        attempts = (self.retries if max_retries is None else max_retries) + 1
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            self._throttle(host)
            try:
                resp = self._client.request(method, url, **kwargs)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                logger.debug("Request error %s %s (attempt %d/%d): %s", method, url, attempt, attempts, exc)
            else:
                if resp.status_code not in RETRY_STATUSES or attempt == attempts:
                    return resp
                last_exc = httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}", request=resp.request, response=resp
                )
                retry_after = _retry_after_seconds(resp)
                if retry_after is not None:
                    time.sleep(min(retry_after, 60))
                    continue
            if attempt < attempts:
                time.sleep(self.backoff_base ** attempt * (0.5 + random.random() / 2))
        assert last_exc is not None
        if isinstance(last_exc, httpx.HTTPStatusError):
            return last_exc.response
        raise last_exc

    def get(self, url: str, *, check_robots: bool = False, **kwargs) -> httpx.Response:
        """GET with retries. Raises httpx.HTTPStatusError on a final non-2xx status."""
        if check_robots and not self.allowed_by_robots(url):
            raise RobotsDisallowed(url)
        resp = self._request("GET", url, **kwargs)
        resp.raise_for_status()
        return resp

    def post(self, url: str, **kwargs) -> httpx.Response:
        """POST without automatic raise; caller inspects the response."""
        return self._request("POST", url, **kwargs)


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    value = resp.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None
