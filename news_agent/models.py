"""Shared data structures passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

CATEGORIES: list[str] = [
    "AI & LLMs",
    "AI Agents",
    "AI Development",
    "Computer Vision",
    "AI Infrastructure",
    "AI Industry",
    "Open Source",
    "Technology",
]

CATEGORY_EMOJI = {
    "AI & LLMs": "🧠",
    "AI Agents": "🤖",
    "AI Development": "🛠",
    "Computer Vision": "👁",
    "AI Infrastructure": "⚡",
    "AI Industry": "🏢",
    "Open Source": "📦",
    "Technology": "💻",
}


@dataclass
class Article:
    """A single news item as collected from a source."""

    title: str
    url: str
    source: str
    source_type: str = "rss"
    published_at: datetime | None = None  # timezone-aware UTC
    description: str = ""
    content: str = ""
    category_hint: str | None = None
    source_weight: float = 1.0
    metrics: dict[str, Any] = field(default_factory=dict)  # points, comments, stars, upvotes

    # Filled in by later stages
    url_key: str = ""
    category: str | None = None
    keyword_score: float = 0.0
    heuristic_score: float = 0.0
    priority_score: float = 0.0
    also_reported_by: list[dict[str, str]] = field(default_factory=list)
    llm_assessment: dict[str, Any] = field(default_factory=dict)
    db_id: int | None = None

    @property
    def coverage(self) -> int:
        return 1 + len(self.also_reported_by)


@dataclass
class StorySummary:
    article: Article
    headline: str
    category: str
    what_happened: str
    why_it_matters: str
    technical_highlights: str
    practical_use: str = ""

    @property
    def url(self) -> str:
        return self.article.url


@dataclass
class Briefing:
    date_label: str
    briefing_date: str  # ISO date in the configured timezone
    overview: str
    stories: list[StorySummary]
    top_story_indices: list[int] = field(default_factory=list)
    quiet_day: bool = False
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def top_stories(self) -> list[StorySummary]:
        picked = [self.stories[i] for i in self.top_story_indices if 0 <= i < len(self.stories)]
        if len(picked) < min(3, len(self.stories)):
            for story in self.stories:
                if story not in picked:
                    picked.append(story)
                if len(picked) >= 3:
                    break
        return picked[:3]
