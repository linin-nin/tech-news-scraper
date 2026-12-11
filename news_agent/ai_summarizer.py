"""LLM-generated story summaries and the briefing overview (with an extractive fallback)."""

from __future__ import annotations

import json
import logging
import re

from .llm import LLMClient, LLMError
from .models import CATEGORIES, Article, StorySummary

logger = logging.getLogger(__name__)

SUMMARY_SYSTEM = """You write a concise daily AI & technology briefing for a hands-on AI engineer \
(Python, LLMs, AI agents/MCP, computer vision, NVIDIA/CUDA/TensorRT, edge AI).

Accuracy rules:
- Use ONLY facts present in the provided source text. Never invent numbers, benchmarks, dates, prices, \
versions or quotes. If a detail is not in the text, leave it out.
- If the source text is thin, keep the fields short rather than padding them.

Style: plain, specific, no hype words ("revolutionary", "game-changing"). Each field is 1-2 sentences \
(technical_highlights may be up to 3 short items separated by "; "). Write practical_use only when there is \
a concrete way developers can use it (a library, API, model weights, repo, technique); otherwise "".
The overview is 2-3 sentences on the most important developments of the day. top_ids lists the ids of \
the 3 stories most worth reading, most important first."""

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "top_ids": {"type": "array", "items": {"type": "integer"}},
        "stories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "headline": {"type": "string"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "what_happened": {"type": "string"},
                    "why_it_matters": {"type": "string"},
                    "technical_highlights": {"type": "string"},
                    "practical_use": {"type": "string"},
                },
                "required": [
                    "id", "headline", "category", "what_happened", "why_it_matters",
                    "technical_highlights", "practical_use",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["overview", "top_ids", "stories"],
    "additionalProperties": False,
}

_WHY_BY_CATEGORY = {
    "AI & LLMs": "Changes in model capability and availability affect which models developers can build on.",
    "AI Agents": "Agent tooling is evolving quickly; this may change how agentic applications are built.",
    "AI Development": "New developer tooling can reduce effort when building and shipping AI applications.",
    "Computer Vision": "Relevant for teams building detection, recognition and video-analytics systems.",
    "AI Infrastructure": "Hardware and runtime changes affect inference cost, latency and deployment options.",
    "AI Industry": "Industry moves shape which platforms, vendors and models are likely to matter.",
    "Open Source": "Open-source projects can be adopted, inspected and extended directly.",
    "Technology": "A broader technology shift that may affect software engineering practice.",
}


def _first_sentences(text: str, n: int = 2, limit: int = 350) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = " ".join(parts[:n]).strip()
    if len(out) > limit:
        out = out[: limit - 1].rsplit(" ", 1)[0] + "…"
    return out


def fallback_summaries(articles: list[Article]) -> tuple[str, list[StorySummary], list[int]]:
    """Extractive summaries used when no LLM is configured or the LLM call fails."""
    stories = []
    for art in articles:
        body = art.description or art.content or art.title
        highlights = []
        m = art.metrics
        if m.get("points"):
            highlights.append(f"{m['points']} points on Hacker News")
        if m.get("stars"):
            highlights.append(f"{m['stars']:,} GitHub stars")
        if m.get("stars_today"):
            highlights.append(f"{m['stars_today']:,} stars today")
        if m.get("upvotes"):
            highlights.append(f"{m['upvotes']} upvotes on Hugging Face Papers")
        if art.also_reported_by:
            highlights.append("also covered by " + ", ".join(r["source"] for r in art.also_reported_by[:3]))
        stories.append(
            StorySummary(
                article=art,
                headline=art.title,
                category=art.category or "Technology",
                what_happened=_first_sentences(body),
                why_it_matters=_WHY_BY_CATEGORY.get(art.category or "Technology", ""),
                technical_highlights="; ".join(highlights),
                practical_use="",
            )
        )
    overview = ""
    if stories:
        heads = "; ".join(s.headline for s in stories[:3])
        overview = f"{len(stories)} notable stories today. Leading: {heads}."
    return overview, stories, list(range(min(3, len(stories))))


def summarize(llm: LLMClient | None, articles: list[Article], today: str) -> tuple[str, list[StorySummary], list[int], bool]:
    """Return (overview, summaries, top_indices, used_llm)."""
    if not articles:
        return "", [], [], False
    if llm is None:
        return (*fallback_summaries(articles), False)

    payload = []
    for i, art in enumerate(articles):
        source_text = art.content or art.description
        payload.append(
            {
                "id": i,
                "title": art.title,
                "category_suggestion": art.category,
                "source": art.source,
                "url": art.url,
                "published": art.published_at.strftime("%Y-%m-%d") if art.published_at else "unknown",
                "metrics": {k: v for k, v in art.metrics.items() if k != "discussion_url"},
                "also_reported_by": [r["source"] for r in art.also_reported_by],
                "source_text": source_text[:6000],
            }
        )
    user = (
        f"Date: {today}\n\nWrite the briefing entries for these {len(articles)} stories "
        "(one entry per id, same ids):\n\n" + json.dumps(payload, ensure_ascii=False, indent=1)
    )
    try:
        data = llm.complete_json(SUMMARY_SYSTEM, user, SUMMARY_SCHEMA, max_tokens=16000)
    except LLMError as exc:
        logger.error("LLM summarization failed, using extractive summaries: %s", exc)
        return (*fallback_summaries(articles), False)

    by_id = {}
    for s in data.get("stories", []):
        if isinstance(s.get("id"), int) and 0 <= s["id"] < len(articles):
            by_id[s["id"]] = s

    _, fallback, _ = fallback_summaries(articles)
    summaries = []
    for i, art in enumerate(articles):
        s = by_id.get(i)
        if not s or not s.get("what_happened"):
            summaries.append(fallback[i])
            continue
        category = s.get("category") if s.get("category") in CATEGORIES else (art.category or "Technology")
        art.category = category
        summaries.append(
            StorySummary(
                article=art,
                headline=(s.get("headline") or art.title).strip(),
                category=category,
                what_happened=s["what_happened"].strip(),
                why_it_matters=(s.get("why_it_matters") or "").strip(),
                technical_highlights=(s.get("technical_highlights") or "").strip(),
                practical_use=(s.get("practical_use") or "").strip(),
            )
        )
    top = [i for i in data.get("top_ids", []) if isinstance(i, int) and 0 <= i < len(articles)]
    top = list(dict.fromkeys(top))[:3]
    return (data.get("overview") or "").strip(), summaries, top, True
