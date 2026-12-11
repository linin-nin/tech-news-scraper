"""Article content extraction for selected stories (robots.txt-aware)."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from bs4 import BeautifulSoup

from .http_client import HttpClient, RobotsDisallowed
from .models import Article

logger = logging.getLogger(__name__)

_BOILERPLATE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe", "button"]
_BOILERPLATE_CLASS = re.compile(r"(cookie|newsletter|subscribe|related|share|social|comment|promo|advert|sidebar|footer|nav)", re.I)


def extract_main_text(html: str, max_chars: int = 6000) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(_BOILERPLATE_TAGS):
        tag.decompose()
    for tag in soup.find_all(attrs={"class": _BOILERPLATE_CLASS}):
        if tag.name not in ("body", "html", "article", "main"):
            tag.decompose()

    container = soup.find("article") or soup.find("main") or soup.find(attrs={"role": "main"})
    if container is None:
        # Pick the element containing the most paragraph text.
        best, best_len = soup.body or soup, 0
        for parent in soup.find_all(["div", "section"]):
            length = sum(len(p.get_text()) for p in parent.find_all("p", recursive=False))
            if length > best_len:
                best, best_len = parent, length
        container = best

    blocks = []
    for el in container.find_all(["h1", "h2", "h3", "p", "li", "pre"]):
        text = re.sub(r"\s+", " ", el.get_text(" ")).strip()
        if len(text) >= 30 or el.name in ("h1", "h2", "h3"):
            blocks.append(text)
    text = "\n".join(dict.fromkeys(blocks))  # drop exact repeats, keep order

    if len(text) < 200:
        meta = soup.find("meta", attrs={"property": "og:description"}) or soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            text = (text + "\n" + meta["content"]).strip()
    return text[:max_chars]


def _fetch_with_playwright(url: str, timeout_ms: int = 30000) -> str | None:  # pragma: no cover - optional
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.warning("USE_PLAYWRIGHT=true but playwright is not installed")
        return None
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page()
            page.goto(url, timeout=timeout_ms, wait_until="networkidle")
            return page.content()
        finally:
            browser.close()


class ArticleScraper:
    def __init__(self, http: HttpClient, max_chars: int = 6000, use_playwright: bool = False, max_workers: int = 4):
        self.http = http
        self.max_chars = max_chars
        self.use_playwright = use_playwright
        self.max_workers = max_workers

    def enrich(self, article: Article) -> Article:
        """Populate `article.content` from the original page, keeping feed content as fallback."""
        if len(article.content) >= 1500 or article.url.startswith("https://github.com/"):
            # Feed already supplied full text, or a repo page (description is enough).
            return article
        try:
            resp = self.http.get(article.url, check_robots=True, headers={"Accept": "text/html"})
            if "html" not in resp.headers.get("content-type", "html"):
                return article
            text = extract_main_text(resp.text, self.max_chars)
            if len(text) < 300 and self.use_playwright:
                html = _fetch_with_playwright(article.url)
                if html:
                    text = extract_main_text(html, self.max_chars)
            if len(text) > len(article.content):
                article.content = text
        except RobotsDisallowed:
            logger.info("robots.txt disallows %s; using feed summary only", article.url)
        except Exception as exc:
            logger.warning("Could not fetch article %s: %s", article.url, exc)
        return article

    def enrich_all(self, articles: list[Article]) -> list[Article]:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self.enrich, articles))
