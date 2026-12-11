"""Relevance, recency and quality filtering."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .models import Article

logger = logging.getLogger(__name__)

# Category keyword rules: (regex, weight). Matched case-insensitively against title + description.
CATEGORY_KEYWORDS: dict[str, list[tuple[str, float]]] = {
    "AI & LLMs": [
        (r"\bllms?\b", 3), (r"large language models?", 3), (r"\bgpt-?\d", 3), (r"\bclaude\b", 3),
        (r"\bgemini\b", 3), (r"\bllama\b", 3), (r"\bmistral\b", 2.5), (r"\bqwen\b", 2.5),
        (r"\bdeepseek\b", 2.5), (r"\bopenai\b", 2), (r"\banthropic\b", 2), (r"\bdeepmind\b", 2),
        (r"foundation models?", 2.5), (r"\bbenchmarks?\b", 1.5), (r"\breasoning models?\b", 2.5),
        (r"\bfine-?tun", 2), (r"\btransformers?\b", 1.5), (r"\bmodel release", 2), (r"\bmultimodal\b", 2),
        (r"\bai models?\b", 2.5), (r"\bchatgpt\b", 2), (r"\brlhf\b|\breinforcement learning\b", 2),
        (r"\bembedding", 1.5), (r"\bcontext window\b", 2), (r"\btokeni[sz]", 1),
    ],
    "AI Agents": [
        (r"\bagents?\b", 2), (r"\bagentic\b", 3), (r"\bmcp\b|model context protocol", 3.5),
        (r"tool[- ]calling|function[- ]calling|tool use", 3), (r"multi-?agent", 3.5),
        (r"autonomous agents?", 3), (r"\blanggraph\b|\bcrewai\b|\bautogen\b|agent sdk", 3),
        (r"computer use|browser agent", 2.5), (r"coding agents?|\bcopilot\b|claude code|\bcodex\b|\bcursor\b", 2.5),
    ],
    "AI Development": [
        (r"\bpython\b", 1.5), (r"\bpytorch\b", 3), (r"\btensorflow\b|\bjax\b", 2.5), (r"\bapis?\b", 1),
        (r"\bsdks?\b", 2), (r"\blangchain\b|\bllamaindex\b|\bdspy\b", 3), (r"\bhugging ?face\b", 2),
        (r"\bvllm\b|\bollama\b|llama\.cpp|\bsglang\b", 3), (r"\brag\b|retrieval[- ]augmented", 3),
        (r"\bvector (db|database|search)", 2.5), (r"developer tools?|\bdevtools?\b", 1.5),
        (r"\binference\b", 1.5), (r"\bquantiz", 2.5), (r"\bopen[- ]weights?\b", 2.5), (r"\bevals?\b", 1),
    ],
    "Computer Vision": [
        (r"\byolo\w*", 4), (r"object detection", 4), (r"computer vision", 4), (r"\bvlms?\b", 3.5),
        (r"vision[- ]language", 3.5), (r"image (recognition|segmentation|generation|classification)", 3),
        (r"\bsegment anything\b|\bsam ?\d?\b", 3), (r"video (analytics|understanding|generation)", 3),
        (r"\bopencv\b", 3), (r"pose estimation|tracking|\bocr\b", 2), (r"diffusion models?", 2.5),
        (r"text-to-(image|video)", 2.5), (r"real-time (ai|vision|detection)", 3),
    ],
    "AI Infrastructure": [
        (r"\bnvidia\b", 2.5), (r"\bcuda\b", 3.5), (r"\btensorrt\b", 4), (r"\bgpus?\b", 2.5),
        (r"\bh100\b|\bh200\b|\bb200\b|\bgb200\b|\bblackwell\b|\brubin\b|\bhopper\b", 3),
        (r"edge ai|on-device|\bjetson\b", 3), (r"\btpus?\b|\bnpus?\b|ai chips?|accelerators?", 2.5),
        (r"\bamd\b|\brocm\b|\bmi\d{3}\b", 2), (r"data ?cent(er|re)s?", 1.5), (r"\btriton\b", 2.5),
        (r"\bai hardware\b|\bsemiconductor", 2),
    ],
    "AI Industry": [
        (r"\bacquir|\bacquisition\b", 2), (r"\bfunding\b|\braises?\b|series [a-f]\b|valuation", 2),
        (r"\bipo\b", 1.5), (r"\bpartnership\b", 1), (r"\bregulat|\bai act\b|\bpolicy\b", 1.5),
        (r"\bai startups?\b", 2.5), (r"\blawsuit\b|\bcopyright\b", 1),
        (r"\bartificial intelligence\b|\bgenerative ai\b|\bgenai\b|\bai\b", 1.5),
    ],
    "Open Source": [
        (r"\bopen[- ]source\b", 3), (r"\bgithub\b", 1.5), (r"\brepo(sitory)?\b", 1),
        (r"\bapache 2\.0\b|\bmit licen[sc]e\b", 2), (r"\bshow hn\b", 1.5), (r"\breleased? on github\b", 2),
    ],
    "Technology": [
        (r"\brust\b|\bgolang\b|\btypescript\b|\bkubernetes\b|\bdocker\b|\blinux\b", 1.5),
        (r"\bsecurity vulnerabilit|\bcve-\d+|\bsupply[- ]chain attack", 1.5),
        (r"\bprogramming\b|\bsoftware engineering\b|\bcompiler\b|\bdatabase\b", 1.2),
        (r"\bwebassembly\b|\bwasm\b|\bquantum computing\b", 1.5),
    ],
}

_COMPILED = {cat: [(re.compile(p, re.I), w) for p, w in rules] for cat, rules in CATEGORY_KEYWORDS.items()}

# AI-specific signals; a general-tech item needs at least one of these (or a strong
# Technology score) to pass when its source has `require_keywords: true`.
_AI_SIGNAL = re.compile(
    r"\b(ai|a\.i\.|llms?|gpt|machine learning|deep learning|neural|agents?|agentic|mcp|model|models|"
    r"nvidia|cuda|gpu|inference|transformer|openai|anthropic|deepmind|gemini|claude|llama|"
    r"hugging ?face|pytorch|yolo|computer vision|diffusion|chatbot|copilot|rag|embedding)\b",
    re.I,
)

# Low-value content patterns.
_EXCLUDE = re.compile(
    r"(\bdeals?\b.*\b(off|sale|discount)|\bbest .+ (of|for) 20\d\d\b|gift guide|\bcoupon|promo code|"
    r"\bsponsored\b|\bwebinar\b|\bpodcast\b|\bnewsletter\b|how to watch|\blivestream\b|"
    r"\b(iphone|galaxy|pixel) \d+ (case|review)|\bwordle\b|\bhoroscope|\bprice drop\b|\bweekly recap\b|"
    r"\bthis week in\b|\bhiring\b|\bwho is hiring\b|\bcrypto(currency)? (price|pump)|\bmemecoin)",
    re.I,
)


def score_keywords(article: Article) -> tuple[float, str | None]:
    """Return (relevance score, best category) from keyword matches."""
    text = f"{article.title} {article.title} {article.description[:600]}"  # title counts double
    per_cat: dict[str, float] = {}
    for cat, rules in _COMPILED.items():
        total = 0.0
        for rx, weight in rules:
            hits = len(rx.findall(text))
            if hits:
                total += weight * min(hits, 3)
        if total:
            per_cat[cat] = total
    if not per_cat:
        return 0.0, None
    # Prefer specific categories over the catch-all industry/technology buckets on ties.
    specificity = {"AI Industry": 0.85, "Technology": 0.8}
    best = max(per_cat, key=lambda c: per_cat[c] * specificity.get(c, 1.0))
    return sum(per_cat.values()), best


@dataclass
class FilterStats:
    kept: int = 0
    rejected: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict:
        return {"kept": self.kept, "rejected": dict(self.rejected)}


def filter_articles(
    articles: list[Article],
    now: datetime,
    lookback_hours: int,
    require_keywords_sources: set[str],
    min_keyword_score: float = 2.0,
) -> tuple[list[Article], FilterStats]:
    stats = FilterStats()
    kept: list[Article] = []
    cutoff = now - timedelta(hours=lookback_hours)
    for art in articles:
        reason = _reject_reason(art, now, cutoff, require_keywords_sources, min_keyword_score)
        if reason:
            stats.rejected[reason] += 1
            logger.debug("Rejected (%s): %s", reason, art.title)
            continue
        kept.append(art)
    stats.kept = len(kept)
    return kept, stats


def _reject_reason(
    art: Article,
    now: datetime,
    cutoff: datetime,
    require_keywords_sources: set[str],
    min_keyword_score: float,
) -> str | None:
    if not art.title or len(art.title) < 8:
        return "no_title"
    if not art.url.startswith(("http://", "https://")):
        return "bad_url"
    if art.published_at is not None:
        if art.published_at < cutoff:
            return "outdated"
        if art.published_at > now + timedelta(hours=12):
            return "future_date"
    if _EXCLUDE.search(art.title):
        return "low_value"

    art.keyword_score, art.category = score_keywords(art)
    if art.category is None:
        art.category = art.category_hint or "Technology"

    if art.source in require_keywords_sources:
        has_ai_signal = bool(_AI_SIGNAL.search(art.title) or _AI_SIGNAL.search(art.description[:300]))
        strong_tech = art.category == "Technology" and art.keyword_score >= 3
        if art.keyword_score < min_keyword_score or not (has_ai_signal or strong_tech):
            return "irrelevant"
    return None
