"""End-to-end pipeline tests with mocked sources, Telegram and LLM."""

from __future__ import annotations

import json
from datetime import timedelta

import httpx
import pytest
from conftest import NOW, FakeLLM, hours_ago, rss

from news_agent.database import ArticleRecord, Database
from news_agent.http_client import HttpClient
from news_agent.pipeline import NewsAgent, run_lock
from news_agent.scheduler import daily_trigger, should_catch_up
from news_agent.source_manager import SourceManager, load_sources
from news_agent.telegram_bot import TelegramClient

SOURCES_YAML = """
sources:
  - {name: Official, type: rss, url: "https://official.example/rss", weight: 2.0, category_hint: "AI & LLMs"}
  - {name: News, type: rss, url: "https://news.example/rss", weight: 1.2, category_hint: "AI Industry"}
  - {name: Hacker News, type: hackernews, weight: 1.0, require_keywords: true, min_points: 50}
  - {name: Broken, type: rss, url: "https://broken.example/rss"}
  - {name: Lab Page, type: html_links, url: "https://lab.example/news", link_pattern: "^/news/[a-z0-9-]+$", weight: 1.8}
"""


def official_items(extra=()):
    return [
        {"title": "Introducing GPT-6 with native agent mode", "link": "https://official.example/gpt-6",
         "date": hours_ago(3), "description": "GPT-6 is our new flagship LLM with tool calling and MCP support."},
        {"title": "NVIDIA TensorRT-LLM adds FP4 inference on Blackwell GPUs", "link": "https://official.example/trt",
         "date": hours_ago(6), "description": "CUDA kernels and FP4 quantization for faster LLM inference."},
        {"title": "An old LLM announcement", "link": "https://official.example/old", "date": hours_ago(24 * 9)},
        *extra,
    ]


NEWS_ITEMS = [
    {"title": "OpenAI unveils GPT-6 with native agent mode - TechNews", "link": "https://news.example/gpt6?utm_source=rss",
     "date": hours_ago(2), "description": "OpenAI launched GPT-6, a model with agents."},
    {"title": "Ultralytics YOLO26 brings real-time object detection to edge devices", "link": "https://news.example/yolo",
     "date": hours_ago(8), "description": "The YOLO computer vision model runs on Jetson with TensorRT."},
    {"title": "Best laptop deals: 30% off sale on AI PCs", "link": "https://news.example/deals", "date": hours_ago(1)},
]

LAB_PAGE_V1 = '<a href="/news/older-post"><h3>An older research post about llama models</h3></a>'
LAB_PAGE_V2 = LAB_PAGE_V1 + '<a href="/news/new-agent-sdk"><h3>New agent SDK with MCP tool calling for llama</h3></a>'

ARTICLE_HTML = "<html><body><article><p>{}</p></article></body></html>".format(
    "Full article text with technical details about the release, benchmarks and the API. " * 5
)


class World:
    """Mutable fake internet."""

    def __init__(self, router):
        self.router = router
        self.official = official_items()
        self.news = list(NEWS_ITEMS)
        self.lab = LAB_PAGE_V1
        self.telegram_mode = "ok"  # ok | down
        self.sent: list[dict] = []
        r = router
        r.add(r"robots\.txt", lambda req: httpx.Response(404))
        r.add(r"official\.example/rss", lambda req: httpx.Response(200, text=rss(self.official)))
        r.add(r"news\.example/rss", lambda req: httpx.Response(200, text=rss(self.news)))
        r.add(r"broken\.example", lambda req: httpx.Response(500))
        r.add(r"lab\.example/news$", lambda req: httpx.Response(200, text=self.lab))
        r.add(r"hn\.algolia\.com", lambda req: httpx.Response(200, json={"hits": [
            {"title": "Show HN: Open-source MCP server for Postgres agents", "url": "https://github.com/acme/pg-mcp",
             "objectID": "1", "points": 400, "num_comments": 80, "created_at_i": int(hours_ago(5).timestamp())},
            {"title": "My woodworking journey", "url": "https://blog.example/wood", "objectID": "2",
             "points": 300, "created_at_i": int(hours_ago(5).timestamp())},
            {"title": "OpenAI launches GPT-6 with native agent mode", "url": "https://official.example/gpt-6",
             "objectID": "3", "points": 1500, "created_at_i": int(hours_ago(2).timestamp())},
        ]}))
        r.add(r"api\.telegram\.org", self.telegram)
        r.add(r"(official|news|lab)\.example/", lambda req: httpx.Response(200, text=ARTICLE_HTML,
                                                                           headers={"content-type": "text/html"}))

    def telegram(self, request):
        if self.telegram_mode == "down":
            return httpx.Response(502, json={"ok": False, "description": "Bad Gateway"})
        self.sent.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": len(self.sent)}})

    @property
    def sent_text(self) -> str:
        return "\n".join(m["text"] for m in self.sent)


@pytest.fixture
def world(router):
    return World(router)


def make_agent(settings, router, llm=None) -> NewsAgent:
    settings.sources_file.write_text(SOURCES_YAML)
    http = HttpClient("Test/1.0", retries=0, per_host_delay=0, transport=router.transport(), backoff_base=0.01)
    db = Database(settings.database_url)
    db.create_all()
    tg = TelegramClient(settings.telegram_bot_token, transport=router.transport(), backoff_base=0.001, max_attempts=2)
    return NewsAgent(settings, db, http, SourceManager(load_sources(settings.sources_file), http), llm, tg)


def statuses(agent) -> dict[str, str]:
    with agent.db.session() as s:
        return {r.url: r.status for r in s.query(ArticleRecord)}


def test_full_run_delivers_once_and_skips_duplicates(settings, router, world):
    agent = make_agent(settings, router, FakeLLM())
    out = agent.run(now=NOW)
    assert out.status == "success", out.message
    assert world.sent, "no Telegram message sent"
    text = world.sent_text

    assert "Friday, 11 December 2026" in text  # date in Phnom Penh time
    assert "Top 3 worth reading" in text and "Big day for AI." in text
    assert text.count("Introducing GPT-6") + text.count("OpenAI unveils GPT-6") >= 1
    assert "[AI Agents] Introducing GPT-6" in text or "Introducing GPT-6" in text
    assert "OpenAI unveils GPT-6" not in text.split("Top 3")[1]  # cross-source duplicate merged
    assert "TensorRT-LLM" in text and "YOLO26" in text and "pg-mcp" in text
    assert "laptop deals" not in text and "woodworking" not in text and "old LLM announcement" not in text
    assert "older research post" not in text  # undated back catalogue on first crawl = baseline only
    assert all(len(m["text"]) <= 4096 for m in world.sent)

    assert out.stats["sources_failed"] == ["Broken"]
    assert out.stats["llm_ranking"] and out.stats["llm_summary"]
    st = statuses(agent)
    assert st["https://official.example/gpt-6"] == "delivered"
    assert st["https://news.example/deals"] == "processed"
    assert st["https://lab.example/news/older-post"] == "processed"

    # Second run on the same day: nothing is re-sent.
    n = len(world.sent)
    again = agent.run(now=NOW + timedelta(hours=2))
    assert again.status == "skipped" and len(world.sent) == n

    # Next day: only genuinely new items are delivered.
    world.official = official_items(extra=[{
        "title": "PyTorch 3.0 released with compiled CUDA graphs for LLM inference",
        "link": "https://official.example/pytorch3", "date": NOW + timedelta(hours=20),
    }])
    world.lab = LAB_PAGE_V2
    next_day = agent.run(now=NOW + timedelta(days=1))
    assert next_day.status == "success"
    day2 = "\n".join(m["text"] for m in world.sent[n:])
    assert "PyTorch 3.0" in day2 and "New agent SDK" in day2
    assert "TensorRT-LLM" not in day2 and "GPT-6" not in day2


def test_telegram_outage_then_resume(settings, router, world):
    agent = make_agent(settings, router)
    world.telegram_mode = "down"
    out = agent.run(now=NOW)
    assert out.status == "failed"
    rec = agent.db.get_delivery(agent.briefing_date(NOW), "42")
    assert rec.status == "failed" and rec.chunks_sent == 0
    assert "delivered" not in statuses(agent).values()

    world.telegram_mode = "ok"
    resumed = agent.resume_pending(now=NOW)
    assert resumed.status == "success"
    assert world.sent and "Introducing GPT-6" in world.sent_text
    assert "delivered" in statuses(agent).values()
    assert agent.run(now=NOW).status == "skipped"  # no duplicate notification


def test_partial_delivery_resumes_from_failed_part(settings, router, world):
    agent = make_agent(settings, router)
    run_id = agent.db.start_run("2026-12-11", "test")
    rec = agent.db.create_delivery("2026-12-11", "42", ["part1", "part2", "part3"], [], run_id)
    agent.db.update_delivery(rec.id, chunks_sent=1, status="failed")
    assert agent.resume_pending(now=NOW).status == "success"
    assert [m["text"] for m in world.sent] == ["part2", "part3"]


def test_run_without_llm_uses_fallbacks(settings, router, world):
    agent = make_agent(settings, router, llm=None)
    out = agent.run(now=NOW)
    assert out.status == "success"
    assert not out.stats["llm_ranking"] and not out.stats["llm_summary"]
    assert "What happened:" in world.sent_text


def test_llm_outage_still_delivers(settings, router, world):
    agent = make_agent(settings, router, FakeLLM(fail=True))
    out = agent.run(now=NOW)
    assert out.status == "success" and "llm_error" in out.stats
    assert "What happened:" in world.sent_text


def test_quiet_day_sends_short_update(settings, router, world):
    world.official = [{"title": "An old LLM announcement", "link": "https://official.example/old", "date": hours_ago(24 * 9)}]
    world.news = [NEWS_ITEMS[2]]
    router.routes = [r for r in router.routes if "algolia" not in r[0].pattern]
    router.add(r"hn\.algolia\.com", httpx.Response(200, json={"hits": []}))
    agent = make_agent(settings, router)
    out = agent.run(now=NOW)
    assert out.status == "success" and out.briefing.quiet_day
    assert len(world.sent) == 1 and "Quiet day" in world.sent[0]["text"]


def test_dry_run_sends_and_stores_nothing(settings, router, world):
    agent = make_agent(settings, router)
    out = agent.run(dry_run=True, now=NOW)
    assert out.status == "dry_run" and out.messages
    assert world.sent == [] and statuses(agent) == {}


def test_force_resends(settings, router, world):
    agent = make_agent(settings, router)
    agent.run(now=NOW)
    n = len(world.sent)
    assert agent.run(now=NOW, force=True).status == "success"
    assert len(world.sent) > n


def test_concurrent_run_is_skipped(settings, router, world):
    agent = make_agent(settings, router)
    with run_lock(settings.data_dir / "news_agent.lock") as got:
        assert got
        assert agent.run(now=NOW).status == "skipped"
    assert world.sent == []


def test_all_sources_down_fails_run(settings, router):
    router.add(r".*", httpx.Response(503))
    agent = make_agent(settings, router)
    out = agent.run(now=NOW)
    assert out.status == "failed" and "All sources failed" in out.message


# ----------------------------------------------------------------- scheduling
def test_daily_trigger_fires_at_8am_phnom_penh(settings):
    trig = daily_trigger(settings)
    fire = trig.get_next_fire_time(None, NOW)  # NOW = 08:30 Phnom Penh, so next is tomorrow
    assert fire.isoformat() == "2026-12-12T08:00:00+07:00"
    assert fire.astimezone(NOW.tzinfo).isoformat() == "2026-12-12T01:00:00+00:00"


def test_catch_up_logic(settings, router, world):
    agent = make_agent(settings, router)
    assert should_catch_up(settings, agent, NOW)  # 08:30, not yet delivered
    assert not should_catch_up(settings, agent, NOW - timedelta(hours=1))  # 07:30: before schedule
    assert not should_catch_up(settings, agent, NOW + timedelta(hours=5))  # 13:30: outside window
    agent.run(now=NOW)
    assert not should_catch_up(settings, agent, NOW)  # already delivered
