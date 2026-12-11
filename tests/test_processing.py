"""Unit tests: filtering, deduplication, ranking, summarization."""

from __future__ import annotations

from datetime import timedelta

from conftest import NOW, FakeLLM, hours_ago

from news_agent.ai_summarizer import fallback_summaries, summarize
from news_agent.deduplicator import canonical_url, deduplicate, drop_previously_delivered, title_similarity
from news_agent.models import Article
from news_agent.news_filter import filter_articles, score_keywords
from news_agent.news_ranker import build_candidate_pool, rank_and_select, score_all, select_stories


def art(title, source="Src", url=None, hours=2, desc="", weight=1.0, **kw) -> Article:
    return Article(
        title=title,
        url=url or f"https://example.com/{abs(hash(title))}",
        source=source,
        published_at=hours_ago(hours) if hours is not None else None,
        description=desc,
        source_weight=weight,
        **kw,
    )


# ------------------------------------------------------------------ dedupe
def test_canonical_url_strips_tracking_and_normalises():
    assert canonical_url("https://www.TechCrunch.com/a/b/?utm_source=rss&id=3#frag") == "techcrunch.com/a/b?id=3"
    assert canonical_url("https://arxiv.org/pdf/2412.01234v3") == canonical_url("https://huggingface.co/papers/2412.01234")
    assert canonical_url("https://github.com/Ultralytics/ultralytics/releases") == "github.com/ultralytics/ultralytics"
    assert canonical_url("https://news.ycombinator.com/item?id=123") == "hn:123"


def test_title_similarity_detects_rewordings_but_not_different_versions():
    assert title_similarity(
        "OpenAI launches GPT-6 with native agent mode",
        "OpenAI unveils GPT-6, its first model with native agents - The Verge",
    ) >= 0.72
    assert title_similarity("OpenAI launches GPT-6", "OpenAI launches GPT-5.5 mini") < 0.72
    assert title_similarity("NVIDIA releases TensorRT-LLM 1.2", "Google announces Gemini 3 Ultra") < 0.3


def test_deduplicate_merges_cluster_and_keeps_most_authoritative():
    items = [
        art("OpenAI launches GPT-6 with native agent mode", source="TechCrunch", weight=1.2),
        art("OpenAI unveils GPT-6, its first model with native agents", source="OpenAI News", weight=2.0,
            url="https://openai.com/index/gpt-6"),
        art("OpenAI launches GPT-6 with native agent mode", source="Hacker News", weight=1.0,
            url="https://openai.com/index/gpt-6?utm_source=hn", metrics={"points": 900}),
        art("Meta releases SAM 3 for video segmentation", source="Meta AI Blog", weight=1.8),
    ]
    out = deduplicate(items)
    assert len(out) == 2
    gpt = next(a for a in out if "GPT-6" in a.title)
    assert gpt.source == "OpenAI News"
    assert {r["source"] for r in gpt.also_reported_by} == {"TechCrunch", "Hacker News"}
    assert gpt.metrics["points"] == 900  # engagement merged from the HN duplicate


def test_drop_previously_delivered():
    items = [art("OpenAI launches GPT-6 with native agent mode"), art("PyTorch 3.0 released")]
    kept, dropped = drop_previously_delivered(items, ["OpenAI launches GPT-6 with native agent mode"])
    assert [a.title for a in kept] == ["PyTorch 3.0 released"]
    assert len(dropped) == 1


# ------------------------------------------------------------------ filter
def test_keyword_categories():
    assert score_keywords(art("Ultralytics YOLO26 brings real-time object detection to edge"))[1] == "Computer Vision"
    assert score_keywords(art("NVIDIA TensorRT 11 speeds up CUDA inference"))[1] == "AI Infrastructure"
    assert score_keywords(art("New MCP server lets agents call tools across apps"))[1] == "AI Agents"
    assert score_keywords(art("Best toasters of 2026"))[0] == 0


def test_filter_removes_outdated_irrelevant_and_low_value():
    items = [
        art("Anthropic releases new Claude model for coding agents", source="HN"),
        art("A history of the bicycle", source="HN"),  # irrelevant on keyword-gated source
        art("Old LLM news from last week", source="HN", hours=24 * 8),  # outdated
        art("Best laptop deals: 40% off sale this weekend on AI PCs", source="Verge"),  # low value
        art("OpenAI blog post without date", source="OpenAI", hours=None),  # undated is allowed
    ]
    kept, stats = filter_articles(items, NOW, lookback_hours=30, require_keywords_sources={"HN"})
    titles = [a.title for a in kept]
    assert titles == ["Anthropic releases new Claude model for coding agents", "OpenAI blog post without date"]
    assert stats.rejected == {"irrelevant": 1, "outdated": 1, "low_value": 1}


# ------------------------------------------------------------------ ranking
def _scored_items():
    items = [
        art("NVIDIA TensorRT-LLM adds FP4 inference for Blackwell GPUs", source="NVIDIA", weight=1.7, hours=3),
        art("New YOLO model for real-time object detection on Jetson", source="HF", weight=1.3, hours=5),
        art("Startup raises seed round for AI note app", source="TC", weight=1.2, hours=20),
        art("MCP agent framework for multi-agent tool calling released", source="GH", weight=1.0, hours=1,
            metrics={"stars": 3000}),
    ]
    kept, _ = filter_articles(items, NOW, 30, set())
    return kept


def test_heuristic_scoring_and_selection_order():
    items = _scored_items()
    score_all(items, NOW, 30)
    pool = build_candidate_pool(items, 10)
    selected = select_stories(pool, max_stories=3, min_score=0, max_per_category=4)
    assert len(selected) == 3
    assert "Startup raises" not in [a.title for a in selected][:2]
    assert all(0 <= a.heuristic_score <= 100 for a in items)


def test_rank_with_llm_drops_duplicates_and_low_scores():
    items = _scored_items()

    class DupLLM(FakeLLM):
        def complete_json(self, system, user, schema, max_tokens=16000):
            out = super().complete_json(system, user, schema, max_tokens)
            # mark id 1 as duplicate of id 0
            for a in out["assessments"]:
                if a["id"] == 1:
                    a["duplicate_of"] = 0
            return out

    selected, info = rank_and_select(
        items, DupLLM(), NOW, lookback_hours=30, pool_size=10, max_stories=10,
        min_score=55, max_per_category=4, recently_delivered=[],
    )
    assert info["llm_ranking"] is True
    titles = [a.title for a in selected]
    assert "Startup raises seed round for AI note app" not in titles  # scored 4/10 -> below threshold
    assert len(selected) == 2  # one strong story was a duplicate
    assert any(r for a in selected for r in a.also_reported_by)


def test_rank_falls_back_to_heuristics_when_llm_fails():
    selected, info = rank_and_select(
        _scored_items(), FakeLLM(fail=True), NOW, lookback_hours=30, pool_size=10, max_stories=10,
        min_score=55, max_per_category=4, recently_delivered=[],
    )
    assert info["llm_ranking"] is False and "llm_error" in info
    assert selected  # heuristic path still produces a briefing


# ------------------------------------------------------------------ summarizer
def test_summarize_with_llm_and_fallback():
    items = _scored_items()[:3]
    overview, stories, top, used = summarize(FakeLLM(), items, "Friday")
    assert used and overview == "Big day for AI." and top == [0, 1, 2]
    assert stories[0].what_happened.startswith("Summary of")

    overview, stories, top, used = summarize(FakeLLM(fail=True), items, "Friday")
    assert not used and len(stories) == 3 and stories[0].what_happened


def test_fallback_summary_includes_metrics():
    a = art("Repo X: MCP toolkit", metrics={"stars": 1234}, desc="A toolkit. It does things. More text.")
    a.category = "AI Agents"
    _, stories, _ = fallback_summaries([a])
    assert "1,234 GitHub stars" in stories[0].technical_highlights
    assert stories[0].what_happened == "A toolkit. It does things."


def test_recency_decay():
    fresh = art("LLM release today", hours=1)
    old = art("LLM release yesterday", hours=28)
    score_all([fresh, old], NOW, 30)
    assert fresh.heuristic_score > old.heuristic_score
    assert NOW - old.published_at == timedelta(hours=28)
