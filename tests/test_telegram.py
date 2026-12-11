"""Telegram formatting, message splitting and API error handling."""

from __future__ import annotations

import json

import httpx
import pytest
from conftest import hours_ago

from news_agent.models import Article, Briefing, StorySummary
from news_agent.telegram_bot import (
    TELEGRAM_LIMIT, TelegramClient, TelegramError, format_briefing, split_messages, strip_html,
)


def story(i: int, category="AI & LLMs", score=80.0, title=None) -> StorySummary:
    a = Article(title=title or f"Story {i}", url=f"https://example.com/s{i}?a=1&b=2", source="Src",
                published_at=hours_ago(1), priority_score=score,
                metrics={"discussion_url": f"https://news.ycombinator.com/item?id={i}"})
    return StorySummary(article=a, headline=title or f"Story {i} <with> & symbols", category=category,
                        what_happened="Something happened.", why_it_matters="It matters.",
                        technical_highlights="A; B", practical_use="Use it.")


def test_format_briefing_structure_and_escaping():
    stories = [story(1, "AI Agents", 70), story(2, "AI & LLMs", 90), story(3, "AI & LLMs", 60), story(4, "Computer Vision", 65)]
    b = Briefing(date_label="Friday, 11 December 2026", briefing_date="2026-12-11", overview="Overview text.",
                 stories=stories, top_story_indices=[1, 0, 3])
    text = "\n\n".join(format_briefing(b))
    assert "Friday, 11 December 2026" in text
    assert "<b>Overview</b>\nOverview text." in text
    assert "Top 3 worth reading" in text
    assert "&lt;with&gt; &amp; symbols" in text  # user text escaped
    assert '<a href="https://example.com/s1?a=1&amp;b=2">' in text  # attribute escaped
    for label in ("What happened:", "Why it matters:", "Technical highlights:", "Practical use:", "Source:"):
        assert label in text
    # categories ordered by best story: LLMs (90) before Agents (70) before CV (65)
    assert text.index("🧠 AI &amp; LLMs") < text.index("🤖 AI Agents") < text.index("👁 Computer Vision")
    assert "[AI &amp; LLMs] Story 2" in text


def test_quiet_day_message():
    b = Briefing(date_label="Friday", briefing_date="2026-12-11", overview="", stories=[], quiet_day=True)
    text = "\n\n".join(format_briefing(b))
    assert "Quiet day" in text and "What happened" not in text


def test_split_messages_respects_limit_and_block_boundaries():
    blocks = [f"<b>Block {i}</b>\n" + "x" * 900 for i in range(12)]
    blocks.append("<b>huge</b> " + "y" * 9000)
    msgs = split_messages(blocks)
    assert all(len(m) <= TELEGRAM_LIMIT for m in msgs)
    assert sum(m.count("<b>Block") for m in msgs) == 12
    for m in msgs:
        assert m.count("<b>") == m.count("</b>")  # no tag split across messages


def test_strip_html():
    assert strip_html('<b>Hi</b> <a href="https://x.y/?a=1&amp;b=2">link</a> &amp;') == "Hi link (https://x.y/?a=1&b=2) &"


def _client(handler) -> TelegramClient:
    return TelegramClient("TOKEN", transport=httpx.MockTransport(handler), backoff_base=0.01, max_attempts=3)


def test_send_message_success_payload():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 7}})

    assert _client(handler).send_message("42", "<b>hi</b>")["message_id"] == 7
    assert seen["url"].endswith("/botTOKEN/sendMessage")
    assert seen["body"]["parse_mode"] == "HTML" and seen["body"]["link_preview_options"] == {"is_disabled": True}


def test_send_message_retries_on_429_and_5xx():
    responses = iter([
        httpx.Response(429, json={"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 0}}),
        httpx.Response(502, json={"ok": False, "description": "Bad Gateway"}),
        httpx.Response(200, json={"ok": True, "result": {"message_id": 1}}),
    ])
    assert _client(lambda r: next(responses)).send_message("42", "hi")["message_id"] == 1


def test_send_message_falls_back_to_plain_text_on_parse_error():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("parse_mode") == "HTML":
            return httpx.Response(400, json={"ok": False, "description": "Bad Request: can't parse entities"})
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 2}})

    _client(handler).send_message("42", "<b>bold</b> &amp; text")
    assert bodies[-1]["text"] == "bold & text" and "parse_mode" not in bodies[-1]


def test_send_message_permanent_error_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(403, json={"ok": False, "description": "Forbidden: bot was blocked by the user"})

    with pytest.raises(TelegramError) as exc:
        _client(handler).send_message("42", "hi")
    assert exc.value.permanent and len(calls) == 1


def test_send_message_network_failure_exhausts_retries():
    def handler(request):
        raise httpx.ConnectError("down", request=request)

    with pytest.raises(TelegramError) as exc:
        _client(handler).send_message("42", "hi")
    assert not exc.value.permanent
