from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest

from news_agent.config import Settings

NOW = datetime(2026, 12, 11, 1, 30, tzinfo=timezone.utc)  # 08:30 in Phnom Penh (UTC+7)


def rfc822(dt: datetime) -> str:
    return format_datetime(dt)


def rss(items: list[dict]) -> str:
    body = "".join(
        f"<item><title>{i['title']}</title><link>{i['link']}</link>"
        f"<description>{i.get('description', '')}</description>"
        f"<pubDate>{rfc822(i['date'])}</pubDate></item>"
        for i in items
    )
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>{body}</channel></rss>'


class Router:
    """httpx MockTransport routing by regex; records requests."""

    def __init__(self) -> None:
        self.routes: list[tuple[re.Pattern, object]] = []
        self.requests: list[httpx.Request] = []

    def add(self, pattern: str, handler) -> None:
        self.routes.append((re.compile(pattern), handler))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        for rx, handler in self.routes:
            if rx.search(url):
                if callable(handler):
                    return handler(request)
                return handler
        return httpx.Response(404, text="not found")

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


class FakeLLM:
    """Deterministic stand-in for an LLM: scores by keywords, writes simple summaries."""

    name = "fake"

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls: list[dict] = []

    def complete_json(self, system, user, schema, max_tokens=16000):
        from news_agent.llm import LLMError

        self.calls.append({"system": system, "user": user, "schema": schema})
        if self.fail:
            raise LLMError("simulated outage")
        payload = json.loads(user[user.index("[") : user.rindex("]") + 1])
        if "assessments" in schema["properties"]:
            out = []
            for item in payload:
                t = item["title"].lower()
                strong = any(k in t for k in ("gpt", "tensorrt", "yolo", "mcp", "agent", "llama", "cuda"))
                score = 9 if strong else 4
                out.append(
                    {
                        "id": item["id"], "category": item["keyword_category_guess"] or "Technology",
                        "relevance": score, "technical_importance": score, "practical_usefulness": score,
                        "novelty_impact": score, "duplicate_of": -1, "stale_repeat": False, "reason": "test",
                    }
                )
            return {"assessments": out}
        stories = [
            {
                "id": item["id"], "headline": item["title"], "category": item["category_suggestion"] or "Technology",
                "what_happened": f"Summary of {item['title']}.", "why_it_matters": "It matters.",
                "technical_highlights": "Detail A; Detail B", "practical_use": "Try it.",
            }
            for item in payload
        ]
        return {"overview": "Big day for AI.", "top_ids": [0, 1, 2], "stories": stories}


@pytest.fixture
def router() -> Router:
    return Router()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(
        telegram_bot_token="123:TEST",
        telegram_chat_ids=["42"],
        llm_provider="none",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        data_dir=tmp_path,
        log_dir=tmp_path / "logs",
        sources_file=tmp_path / "sources.yaml",
        per_host_delay=0.0,
        http_retries=1,
        fetch_article_content=True,
    )
    s.ensure_dirs()
    return s


@pytest.fixture
def now() -> datetime:
    return NOW


def hours_ago(h: float) -> datetime:
    return NOW - timedelta(hours=h)
