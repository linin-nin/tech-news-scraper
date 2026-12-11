"""Telegram briefing formatting (HTML parse mode) and a robust Bot API client."""

from __future__ import annotations

import html
import logging
import re
import time
from urllib.parse import urlsplit

import httpx

from .models import CATEGORIES, CATEGORY_EMOJI, Briefing, StorySummary

logger = logging.getLogger(__name__)

TELEGRAM_LIMIT = 4096
SAFE_LIMIT = 3900  # leave headroom


def esc(text: str) -> str:
    return html.escape(text or "", quote=False)


def _link(url: str, label: str) -> str:
    return f'<a href="{html.escape(url, quote=True)}">{esc(label)}</a>'


def _short_url(url: str, limit: int = 60) -> str:
    parts = urlsplit(url)
    display = (parts.netloc.removeprefix("www.") + parts.path).rstrip("/")
    return display if len(display) <= limit else display[: limit - 1] + "…"


# ------------------------------------------------------------------------ formatting
def format_story(story: StorySummary) -> str:
    lines = [f"<b>[{esc(story.category)}] {esc(story.headline)}</b>"]
    lines.append(f"• <b>What happened:</b> {esc(story.what_happened)}")
    if story.why_it_matters:
        lines.append(f"• <b>Why it matters:</b> {esc(story.why_it_matters)}")
    if story.technical_highlights:
        lines.append(f"• <b>Technical highlights:</b> {esc(story.technical_highlights)}")
    if story.practical_use:
        lines.append(f"• <b>Practical use:</b> {esc(story.practical_use)}")
    source = f"• <b>Source:</b> {_link(story.url, _short_url(story.url))}"
    discussion = story.article.metrics.get("discussion_url")
    if discussion and discussion != story.url:
        source += f" · {_link(discussion, 'HN discussion')}"
    lines.append(source)
    return "\n".join(lines)


def order_by_category(stories: list[StorySummary]) -> list[tuple[str, list[StorySummary]]]:
    """Group stories by category; categories ordered by their best story's priority."""
    groups: dict[str, list[StorySummary]] = {}
    for st in sorted(stories, key=lambda s: s.article.priority_score, reverse=True):
        groups.setdefault(st.category, []).append(st)
    return sorted(
        groups.items(),
        key=lambda kv: (-kv[1][0].article.priority_score, CATEGORIES.index(kv[0]) if kv[0] in CATEGORIES else 99),
    )


def format_briefing(briefing: Briefing) -> list[str]:
    """Render the briefing as Telegram-HTML blocks (each block is self-contained markup)."""
    blocks = [f"<b>🗞 AI &amp; Tech Briefing — {esc(briefing.date_label)}</b>"]

    if briefing.quiet_day or not briefing.stories:
        blocks.append(
            "Quiet day: no significant AI or developer-relevant news passed today's quality bar, "
            "so there is no full briefing. Back tomorrow."
        )
        if briefing.overview:
            blocks.append(esc(briefing.overview))
        return blocks

    if briefing.overview:
        blocks.append(f"<b>Overview</b>\n{esc(briefing.overview)}")

    top_lines = ["<b>⭐ Top 3 worth reading</b>"]
    for i, st in enumerate(briefing.top_stories, 1):
        top_lines.append(f"{i}. {_link(st.url, st.headline)}")
    blocks.append("\n".join(top_lines))

    for category, stories in order_by_category(briefing.stories):
        emoji = CATEGORY_EMOJI.get(category, "•")
        blocks.append(f"━━━━━━━━━━━━\n<b>{emoji} {esc(category)}</b>")
        for st in stories:
            blocks.append(format_story(st))

    stats = briefing.stats
    if stats:
        blocks.append(
            f"<i>{stats.get('selected', len(briefing.stories))} stories selected from "
            f"{stats.get('collected', '?')} items across {stats.get('sources_ok', '?')} sources.</i>"
        )
    return blocks


def strip_html(text: str) -> str:
    text = re.sub(r'<a href="([^"]+)">([^<]*)</a>', lambda m: f"{m.group(2)} ({html.unescape(m.group(1))})", text)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text)


def split_messages(blocks: list[str], limit: int = SAFE_LIMIT) -> list[str]:
    """Pack blocks into messages below Telegram's limit without splitting HTML tags."""
    messages: list[str] = []
    current = ""
    for block in blocks:
        if len(block) > limit:
            # A single oversized block: degrade it to plain text and hard-split.
            plain = esc(strip_html(block))
            pieces = [plain[i : i + limit] for i in range(0, len(plain), limit)]
        else:
            pieces = [block]
        for piece in pieces:
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) > limit and current:
                messages.append(current)
                current = piece
            else:
                current = candidate
    if current:
        messages.append(current)
    return messages


# ------------------------------------------------------------------------ client
class TelegramError(Exception):
    def __init__(self, message: str, permanent: bool = False):
        super().__init__(message)
        self.permanent = permanent


class TelegramClient:
    API = "https://api.telegram.org"

    def __init__(
        self,
        token: str,
        timeout: float = 20.0,
        max_attempts: int = 5,
        transport: httpx.BaseTransport | None = None,
        backoff_base: float = 2.0,
    ):
        self.token = token
        self.max_attempts = max_attempts
        self.backoff_base = backoff_base
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def _call(self, method: str, payload: dict) -> dict:
        url = f"{self.API}/bot{self.token}/{method}"
        last_error = "unknown error"
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self._client.post(url, json=payload)
                data = resp.json() if resp.content else {}
            except (httpx.TransportError, ValueError) as exc:
                last_error = f"network error: {type(exc).__name__}: {exc}"
            else:
                if data.get("ok"):
                    return data.get("result", {})
                desc = data.get("description", f"HTTP {resp.status_code}")
                if resp.status_code == 429:
                    wait = float(data.get("parameters", {}).get("retry_after", 5))
                    logger.warning("Telegram rate limited; retrying after %.0fs", wait)
                    time.sleep(min(wait, 120))
                    continue
                if 400 <= resp.status_code < 500:
                    raise TelegramError(f"{method} failed: {desc}", permanent=True)
                last_error = f"{method} failed: {desc}"
            if attempt < self.max_attempts:
                delay = self.backoff_base ** attempt
                logger.warning("Telegram %s attempt %d failed (%s); retrying in %.0fs", method, attempt, last_error, delay)
                time.sleep(delay)
        raise TelegramError(last_error, permanent=False)

    def send_message(self, chat_id: str, text: str, html_mode: bool = True) -> dict:
        payload = {
            "chat_id": chat_id,
            "text": text,
            "link_preview_options": {"is_disabled": True},
        }
        if html_mode:
            payload["parse_mode"] = "HTML"
        try:
            return self._call("sendMessage", payload)
        except TelegramError as exc:
            if html_mode and exc.permanent and "parse" in str(exc).lower():
                logger.warning("Telegram rejected HTML (%s); resending as plain text", exc)
                return self.send_message(chat_id, strip_html(text)[:TELEGRAM_LIMIT], html_mode=False)
            raise

    def get_me(self) -> dict:
        return self._call("getMe", {})
