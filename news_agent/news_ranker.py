"""Story evaluation: heuristic pre-scoring, LLM assessment, and final selection."""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from datetime import datetime

from .llm import LLMClient, LLMError
from .models import CATEGORIES, Article

logger = logging.getLogger(__name__)

RANK_SYSTEM = """You are the editor of a daily AI & technology briefing for a hands-on AI engineer \
(Python, LLMs, AI agents/MCP, computer vision such as YOLO/VLMs, NVIDIA/CUDA/TensorRT, edge AI).

Evaluate each candidate story strictly from the information given. Score each criterion 0-10:
- relevance: relevance to AI and software development
- technical_importance: technical significance (new models, breakthroughs, major releases)
- practical_usefulness: can developers actually use it now (tools, libraries, APIs, open weights, repos)
- novelty_impact: novelty and impact on the industry

Score low (0-3) for: opinion pieces without news, marketing fluff, minor product tweaks, consumer gadget \
news, politics without technical substance, listicles, and incremental papers with no clear advance.
Mark `duplicate_of` with the id of another candidate that covers the same underlying news (keep the more \
authoritative/complete one unmarked); otherwise -1.
Mark `stale_repeat` true if the story repeats one of the "recently delivered" headlines without \
significant new developments.
Pick the single best-fitting category from the allowed list."""

RANK_SCHEMA = {
    "type": "object",
    "properties": {
        "assessments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "relevance": {"type": "integer"},
                    "technical_importance": {"type": "integer"},
                    "practical_usefulness": {"type": "integer"},
                    "novelty_impact": {"type": "integer"},
                    "duplicate_of": {"type": "integer"},
                    "stale_repeat": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": [
                    "id", "category", "relevance", "technical_importance", "practical_usefulness",
                    "novelty_impact", "duplicate_of", "stale_repeat", "reason",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["assessments"],
    "additionalProperties": False,
}


# ----------------------------------------------------------------------- heuristics
def heuristic_score(article: Article, now: datetime, lookback_hours: int) -> float:
    """0-100 score from keywords, source authority, recency, engagement and coverage."""
    keyword = min(article.keyword_score, 20) / 20 * 40  # 0-40
    authority = min(article.source_weight, 2.0) / 2.0 * 20  # 0-20

    if article.published_at is None:
        recency = 8.0
    else:
        age_h = max(0.0, (now - article.published_at).total_seconds() / 3600)
        recency = 15 * max(0.0, 1 - age_h / max(lookback_hours, 1))  # 0-15

    m = article.metrics
    engagement = 0.0
    if m.get("points"):
        engagement = max(engagement, min(15, math.log10(m["points"] + 1) * 5.5))  # 1000 pts -> 15
    if m.get("stars"):
        engagement = max(engagement, min(15, math.log10(m["stars"] + 1) * 4.5))
    if m.get("stars_today"):
        engagement = max(engagement, min(15, math.log10(m["stars_today"] + 1) * 5.5))
    if m.get("upvotes"):
        engagement = max(engagement, min(15, math.log10(m["upvotes"] + 1) * 7))

    coverage = min(10, (article.coverage - 1) * 4)  # 0-10
    return round(keyword + authority + recency + engagement + coverage, 2)


def score_all(articles: list[Article], now: datetime, lookback_hours: int) -> None:
    for art in articles:
        art.heuristic_score = heuristic_score(art, now, lookback_hours)
        art.priority_score = art.heuristic_score


def build_candidate_pool(articles: list[Article], pool_size: int) -> list[Article]:
    """Top-N by heuristic score, while reserving room so no single category floods the pool."""
    ranked = sorted(articles, key=lambda a: a.heuristic_score, reverse=True)
    per_cat_cap = max(3, pool_size // 3)
    pool: list[Article] = []
    counts: Counter = Counter()
    overflow: list[Article] = []
    for art in ranked:
        if len(pool) >= pool_size:
            break
        if counts[art.category] >= per_cat_cap:
            overflow.append(art)
            continue
        pool.append(art)
        counts[art.category] += 1
    for art in overflow:
        if len(pool) >= pool_size:
            break
        pool.append(art)
    return pool


# ----------------------------------------------------------------------- LLM ranking
def llm_rank(
    llm: LLMClient,
    candidates: list[Article],
    recently_delivered: list[str],
    now: datetime,
    batch_size: int = 40,
) -> list[Article]:
    """Ask the LLM to score candidates. Returns candidates with priority scores updated.

    Candidates flagged as duplicates or stale repeats are removed.
    """
    survivors: list[Article] = []
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        survivors.extend(_rank_batch(llm, batch, recently_delivered, now))
    return survivors


def _rank_batch(llm: LLMClient, batch: list[Article], recently_delivered: list[str], now: datetime) -> list[Article]:
    payload = []
    for i, art in enumerate(batch):
        item = {
            "id": i,
            "title": art.title,
            "source": art.source,
            "published": art.published_at.strftime("%Y-%m-%d %H:%M UTC") if art.published_at else "unknown",
            "summary": art.description[:500],
            "keyword_category_guess": art.category,
        }
        if art.metrics:
            item["metrics"] = {k: v for k, v in art.metrics.items() if k != "discussion_url"}
        if art.also_reported_by:
            item["also_reported_by"] = [r["source"] for r in art.also_reported_by]
        payload.append(item)

    user = (
        f"Today is {now.strftime('%Y-%m-%d')}.\n\n"
        "Recently delivered headlines (last few days):\n"
        + ("\n".join(f"- {t}" for t in recently_delivered[:60]) or "- (none)")
        + "\n\nCandidates:\n"
        + json.dumps(payload, ensure_ascii=False, indent=1)
        + "\n\nAssess every candidate id exactly once."
    )
    result = llm.complete_json(RANK_SYSTEM, user, RANK_SCHEMA, max_tokens=16000)

    by_id = {}
    for a in result.get("assessments", []):
        try:
            by_id[int(a["id"])] = a
        except (KeyError, TypeError, ValueError):
            continue

    kept = []
    for i, art in enumerate(batch):
        a = by_id.get(i)
        if a is None:
            logger.debug("LLM gave no assessment for %r; keeping heuristic score", art.title)
            art.priority_score = art.heuristic_score * 0.8
            kept.append(art)
            continue
        art.llm_assessment = a
        dup = a.get("duplicate_of", -1)
        if isinstance(dup, int) and 0 <= dup < len(batch) and dup != i:
            target = batch[dup]
            if not any(r["url"] == art.url for r in target.also_reported_by):
                target.also_reported_by.append({"source": art.source, "url": art.url})
            logger.info("LLM marked duplicate: %r -> %r", art.title, target.title)
            continue
        if a.get("stale_repeat"):
            logger.info("LLM marked stale repeat: %r", art.title)
            continue
        if a.get("category") in CATEGORIES:
            art.category = a["category"]
        def clamp(key: str) -> float:
            try:
                return max(0.0, min(10.0, float(a.get(key, 0))))
            except (TypeError, ValueError):
                return 0.0

        llm_score = (
            0.30 * clamp("relevance")
            + 0.25 * clamp("technical_importance")
            + 0.25 * clamp("practical_usefulness")
            + 0.20 * clamp("novelty_impact")
        ) * 10
        coverage_bonus = min(5, (art.coverage - 1) * 2)
        art.priority_score = round(0.8 * llm_score + 0.2 * art.heuristic_score + coverage_bonus, 2)
        kept.append(art)
    return kept


# ----------------------------------------------------------------------- selection
def select_stories(
    articles: list[Article], max_stories: int, min_score: float, max_per_category: int
) -> list[Article]:
    ranked = sorted(articles, key=lambda a: a.priority_score, reverse=True)
    selected: list[Article] = []
    counts: Counter = Counter()
    for art in ranked:
        if art.priority_score < min_score:
            break
        if counts[art.category] >= max_per_category:
            continue
        selected.append(art)
        counts[art.category] += 1
        if len(selected) >= max_stories:
            break
    return selected


def rank_and_select(
    articles: list[Article],
    llm: LLMClient | None,
    now: datetime,
    *,
    lookback_hours: int,
    pool_size: int,
    max_stories: int,
    min_score: float,
    max_per_category: int,
    recently_delivered: list[str],
) -> tuple[list[Article], dict]:
    info: dict = {"llm_ranking": False}
    score_all(articles, now, lookback_hours)
    pool = build_candidate_pool(articles, pool_size)
    info["pool"] = len(pool)
    threshold = min_score
    if llm is not None and pool:
        try:
            pool = llm_rank(llm, pool, recently_delivered, now)
            info["llm_ranking"] = True
        except LLMError as exc:
            logger.error("LLM ranking failed, falling back to heuristic ranking: %s", exc)
            info["llm_error"] = str(exc)
    if not info["llm_ranking"]:
        # Heuristic scores sit on a different scale; use a calibrated threshold.
        threshold = min_score * 0.75
    selected = select_stories(pool, max_stories, threshold, max_per_category)
    info["selected"] = len(selected)
    return selected, info
