"""Source configuration and collectors (RSS, Hacker News, GitHub, Hugging Face, HTML link pages)."""

from __future__ import annotations

import calendar
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin

import feedparser
import yaml
from bs4 import BeautifulSoup

from .http_client import HttpClient
from .models import CATEGORIES, Article

logger = logging.getLogger(__name__)


@dataclass
class Source:
    name: str
    type: str
    url: str | None = None
    weight: float = 1.0
    category_hint: str | None = None
    require_keywords: bool = False
    max_items: int = 50
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Source":
        known = {"name", "type", "url", "weight", "category_hint", "require_keywords", "max_items", "enabled"}
        missing = {"name", "type"} - raw.keys()
        if missing:
            raise ValueError(f"Source definition missing {missing}: {raw}")
        hint = raw.get("category_hint")
        if hint and hint not in CATEGORIES:
            raise ValueError(f"Source {raw['name']}: unknown category_hint {hint!r}")
        return cls(
            name=str(raw["name"]),
            type=str(raw["type"]),
            url=raw.get("url"),
            weight=float(raw.get("weight", 1.0)),
            category_hint=hint,
            require_keywords=bool(raw.get("require_keywords", False)),
            max_items=int(raw.get("max_items", 50)),
            enabled=bool(raw.get("enabled", True)),
            params={k: v for k, v in raw.items() if k not in known},
        )


@dataclass
class SourceResult:
    source: Source
    articles: list[Article] = field(default_factory=list)
    error: str | None = None
    duration: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


def load_sources(path: Path) -> list[Source]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    sources = [Source.from_dict(item) for item in data.get("sources", [])]
    names = [s.name for s in sources]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"Duplicate source names in {path}: {dupes}")
    for s in sources:
        if s.type not in COLLECTORS:
            raise ValueError(f"Source {s.name}: unknown type {s.type!r} (known: {sorted(COLLECTORS)})")
    return sources


# --------------------------------------------------------------------------- helpers
def clean_html(text: str | None, limit: int = 1200) -> str:
    if not text:
        return ""
    if "<" in text:
        text = BeautifulSoup(text, "lxml").get_text(" ")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _struct_to_dt(value) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromtimestamp(calendar.timegm(value), tz=timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _article(source: Source, **kwargs) -> Article:
    return Article(
        source=source.name,
        source_type=source.type,
        category_hint=source.category_hint,
        source_weight=source.weight,
        **kwargs,
    )


# --------------------------------------------------------------------------- collectors
def collect_rss(source: Source, http: HttpClient, now: datetime) -> list[Article]:
    resp = http.get(source.url, headers={"Accept": "application/rss+xml, application/atom+xml, application/xml, */*"})
    feed = feedparser.parse(resp.content)
    if feed.bozo and not feed.entries:
        raise ValueError(f"Unparseable feed: {feed.get('bozo_exception')}")
    items = []
    for entry in feed.entries:
        title = clean_html(entry.get("title"), 300)
        link = entry.get("link")
        if not title or not link:
            continue
        published = _struct_to_dt(entry.get("published_parsed") or entry.get("updated_parsed"))
        summary = entry.get("summary") or entry.get("description") or ""
        content = ""
        if entry.get("content"):
            content = clean_html(entry.content[0].get("value", ""), 8000)
        items.append(
            _article(
                source,
                title=title,
                url=link,
                published_at=published,
                description=clean_html(summary),
                content=content,
            )
        )
    return items


def collect_hackernews(source: Source, http: HttpClient, now: datetime) -> list[Article]:
    lookback = int(source.params.get("lookback_hours", 30))
    min_points = int(source.params.get("min_points", 80))
    since = int((now - timedelta(hours=lookback)).timestamp())
    url = (
        "https://hn.algolia.com/api/v1/search_by_date?tags=story"
        f"&numericFilters=created_at_i>{since},points>{min_points}&hitsPerPage={min(source.max_items, 200)}"
    )
    data = http.get(url).json()
    items = []
    for hit in data.get("hits", []):
        title = (hit.get("title") or "").strip()
        if not title:
            continue
        hn_url = f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
        items.append(
            _article(
                source,
                title=title,
                url=hit.get("url") or hn_url,
                published_at=datetime.fromtimestamp(hit["created_at_i"], tz=timezone.utc)
                if hit.get("created_at_i")
                else None,
                description=clean_html(hit.get("story_text")),
                metrics={
                    "points": hit.get("points") or 0,
                    "comments": hit.get("num_comments") or 0,
                    "discussion_url": hn_url,
                },
            )
        )
    return items


def collect_github_search(source: Source, http: HttpClient, now: datetime, token: str | None = None) -> list[Article]:
    topics = source.params.get("topics") or ["llm"]
    days = int(source.params.get("created_within_days", 7))
    min_stars = int(source.params.get("min_stars", 100))
    since = (now - timedelta(days=days)).date().isoformat()
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    seen: set[str] = set()
    items = []
    errors = []
    for topic in topics:
        url = (
            "https://api.github.com/search/repositories"
            f"?q=topic:{topic}+created:>{since}+stars:>{min_stars}&sort=stars&order=desc&per_page=10"
        )
        try:
            data = http.get(url, headers=headers).json()
        except Exception as exc:  # one topic failing should not lose the others
            errors.append(f"{topic}: {exc}")
            continue
        for repo in data.get("items", []):
            if repo["html_url"] in seen:
                continue
            seen.add(repo["html_url"])
            desc = (repo.get("description") or "").strip()
            title = repo["full_name"] + (f": {desc[:110]}" if desc else "")
            items.append(
                _article(
                    source,
                    title=title,
                    url=repo["html_url"],
                    # Dated by discovery: a repo created days ago may only now be gaining traction.
                    # The database ensures each repository is announced at most once.
                    published_at=now,
                    description=f"{desc} (language: {repo.get('language') or 'n/a'}; "
                    f"topics: {', '.join(repo.get('topics', [])[:8])}; created {(repo.get('created_at') or '')[:10]})",
                    metrics={"stars": repo.get("stargazers_count", 0), "forks": repo.get("forks_count", 0)},
                )
            )
    if errors and not items:
        raise RuntimeError("; ".join(errors))
    return items


def collect_github_trending(source: Source, http: HttpClient, now: datetime) -> list[Article]:
    resp = http.get(source.url, check_robots=True, headers={"Accept": "text/html"})
    soup = BeautifulSoup(resp.text, "lxml")
    items = []
    for row in soup.select("article.Box-row"):
        link = row.select_one("h2 a[href]")
        if not link:
            continue
        repo = re.sub(r"\s+", "", link.get_text())
        url = urljoin("https://github.com", link["href"])
        desc_el = row.select_one("p")
        desc = re.sub(r"\s+", " ", desc_el.get_text()).strip() if desc_el else ""
        stars_today = 0
        for span in row.select("span"):
            text = span.get_text(" ", strip=True)
            m = re.search(r"([\d,]+)\s+stars?\s+today", text)
            if m:
                stars_today = int(m.group(1).replace(",", ""))
        items.append(
            _article(
                source,
                title=repo + (f": {desc[:110]}" if desc else ""),
                url=url,
                published_at=now,  # "trending today"
                description=desc,
                metrics={"stars_today": stars_today},
            )
        )
    return items


def collect_huggingface_papers(source: Source, http: HttpClient, now: datetime) -> list[Article]:
    min_upvotes = int(source.params.get("min_upvotes", 10))
    data = http.get(source.url or "https://huggingface.co/api/daily_papers?limit=100").json()
    items = []
    for entry in data:
        paper = entry.get("paper", entry)
        pid = paper.get("id")
        title = clean_html(paper.get("title") or entry.get("title"), 300)
        if not pid or not title:
            continue
        upvotes = int(paper.get("upvotes") or 0)
        if upvotes < min_upvotes:
            continue
        items.append(
            _article(
                source,
                title=title,
                url=f"https://huggingface.co/papers/{pid}",
                published_at=parse_iso(entry.get("publishedAt") or paper.get("publishedAt")),
                description=clean_html(paper.get("summary") or entry.get("summary")),
                metrics={"upvotes": upvotes},
            )
        )
    items.sort(key=lambda a: a.metrics["upvotes"], reverse=True)
    return items


def collect_html_links(source: Source, http: HttpClient, now: datetime) -> list[Article]:
    pattern = re.compile(source.params.get("link_pattern", r".+"))
    resp = http.get(source.url, check_robots=True, headers={"Accept": "text/html"})
    soup = BeautifulSoup(resp.text, "lxml")
    seen: set[str] = set()
    items = []
    for a in soup.find_all("a", href=True):
        href = a["href"].split("#")[0].split("?")[0]
        if not pattern.search(href):
            continue
        url = urljoin(source.url, href)
        if url in seen or url.rstrip("/") == source.url.rstrip("/"):
            continue
        heading = a.find(["h1", "h2", "h3", "h4"])
        title = re.sub(r"\s+", " ", (heading or a).get_text(" ")).strip()
        if len(title) < 12 or len(title.split()) < 4:  # skip nav/category links ("Announcements")
            continue
        seen.add(url)
        items.append(_article(source, title=title[:250], url=url, published_at=None))
    return items


COLLECTORS: dict[str, Callable[..., list[Article]]] = {
    "rss": collect_rss,
    "hackernews": collect_hackernews,
    "github_search": collect_github_search,
    "github_trending": collect_github_trending,
    "huggingface_papers": collect_huggingface_papers,
    "html_links": collect_html_links,
}


class SourceManager:
    def __init__(self, sources: list[Source], http: HttpClient, github_token: str | None = None, max_workers: int = 8):
        self.sources = sources
        self.http = http
        self.github_token = github_token
        self.max_workers = max_workers

    @property
    def enabled_sources(self) -> list[Source]:
        return [s for s in self.sources if s.enabled]

    def collect_source(self, source: Source, now: datetime | None = None) -> SourceResult:
        now = now or datetime.now(timezone.utc)
        start = time.monotonic()
        result = SourceResult(source=source)
        try:
            collector = COLLECTORS[source.type]
            if source.type == "github_search":
                articles = collector(source, self.http, now, token=self.github_token)
            else:
                articles = collector(source, self.http, now)
            result.articles = articles[: source.max_items]
        except Exception as exc:  # isolate failures: one bad source never stops the run
            result.error = f"{type(exc).__name__}: {exc}"[:500]
            logger.warning("Source %r failed: %s", source.name, result.error)
        result.duration = time.monotonic() - start
        logger.info(
            "Source %-32s %s %3d items in %.1fs",
            source.name,
            "OK  " if result.ok else "FAIL",
            len(result.articles),
            result.duration,
        )
        return result

    def collect_all(self, now: datetime | None = None) -> list[SourceResult]:
        now = now or datetime.now(timezone.utc)
        results: list[SourceResult] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self.collect_source, s, now): s for s in self.enabled_sources}
            for fut in as_completed(futures):
                results.append(fut.result())
        order = {s.name: i for i, s in enumerate(self.sources)}
        results.sort(key=lambda r: order[r.source.name])
        return results
