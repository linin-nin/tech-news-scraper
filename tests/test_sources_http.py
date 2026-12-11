"""Collectors, HTTP client behaviour (retries, robots.txt) and article extraction."""

from __future__ import annotations

import json

import httpx
import pytest
from conftest import NOW, hours_ago, rss

from news_agent.http_client import HttpClient, RobotsDisallowed
from news_agent.scraper import ArticleScraper, extract_main_text
from news_agent.models import Article
from news_agent.source_manager import Source, SourceManager, load_sources

TRENDING_HTML = """
<html><body>
<article class="Box-row">
  <h2><a href="/acme/agent-kit"> acme / agent-kit </a></h2>
  <p class="col-9">An MCP-native framework for building multi-agent systems in Python</p>
  <span class="d-inline-block float-sm-right">1,234 stars today</span>
</article>
<article class="Box-row">
  <h2><a href="/foo/bar">foo / bar</a></h2>
  <p>Fast YOLO object detection on edge devices</p>
  <span class="d-inline-block float-sm-right">87 stars today</span>
</article>
</body></html>
"""


def make_http(router, retries=1, robots=True) -> HttpClient:
    return HttpClient("TestAgent/1.0", retries=retries, per_host_delay=0, respect_robots=robots,
                      transport=router.transport(), backoff_base=0.01)


def test_rss_collector(router):
    router.add(r"feed\.example", httpx.Response(200, text=rss([
        {"title": "OpenAI launches GPT-6", "link": "https://openai.com/gpt-6", "date": hours_ago(2),
         "description": "<p>The <b>new</b> model.</p>"},
    ])))
    mgr = SourceManager([Source(name="Feed", type="rss", url="https://feed.example/rss", weight=2.0)], make_http(router))
    [result] = mgr.collect_all(NOW)
    assert result.ok
    [a] = result.articles
    assert a.title == "OpenAI launches GPT-6" and a.description == "The new model."
    assert a.published_at == hours_ago(2).replace(microsecond=0) and a.source_weight == 2.0


def test_hackernews_collector(router):
    router.add(r"hn\.algolia\.com", httpx.Response(200, json={"hits": [
        {"title": "Show HN: Local LLM agent", "url": "https://x.dev/agent", "objectID": "99",
         "points": 321, "num_comments": 50, "created_at_i": int(hours_ago(3).timestamp())},
        {"title": "Ask HN: something", "url": None, "objectID": "100", "points": 90, "created_at_i": int(NOW.timestamp())},
    ]}))
    mgr = SourceManager([Source(name="HN", type="hackernews", params={"min_points": 80})], make_http(router))
    [res] = mgr.collect_all(NOW)
    assert [a.url for a in res.articles] == ["https://x.dev/agent", "https://news.ycombinator.com/item?id=100"]
    assert res.articles[0].metrics["points"] == 321
    assert "points>80" in router.requests[0].url.params["numericFilters"]


def test_github_search_collector(router):
    router.add(r"api\.github\.com/search", httpx.Response(200, json={"items": [
        {"full_name": "acme/mcp-tools", "html_url": "https://github.com/acme/mcp-tools",
         "description": "MCP servers for everything", "stargazers_count": 2500, "forks_count": 10,
         "created_at": "2026-12-08T10:00:00Z", "language": "Python", "topics": ["mcp", "llm"]},
    ]}))
    src = Source(name="GH", type="github_search", params={"topics": ["mcp", "llm"]})
    [res] = SourceManager([src], make_http(router), github_token="tok").collect_all(NOW)
    assert len(res.articles) == 1  # same repo from two topic queries is deduplicated
    assert res.articles[0].metrics["stars"] == 2500
    assert res.articles[0].published_at == NOW and "created 2026-12-08" in res.articles[0].description
    assert router.requests[0].headers["Authorization"] == "Bearer tok"


def test_github_trending_respects_robots_and_parses(router):
    router.add(r"github\.com/robots\.txt", httpx.Response(200, text="User-agent: *\nDisallow: /search\n"))
    router.add(r"github\.com/trending", httpx.Response(200, text=TRENDING_HTML))
    src = Source(name="Trending", type="github_trending", url="https://github.com/trending/python?since=daily")
    [res] = SourceManager([src], make_http(router)).collect_all(NOW)
    assert res.ok, res.error
    assert [a.url for a in res.articles] == ["https://github.com/acme/agent-kit", "https://github.com/foo/bar"]
    assert res.articles[0].metrics["stars_today"] == 1234
    assert res.articles[0].title.startswith("acme/agent-kit: An MCP-native")


def test_robots_disallow_blocks_fetch(router):
    router.add(r"robots\.txt", httpx.Response(200, text="User-agent: *\nDisallow: /\n"))
    http = make_http(router)
    with pytest.raises(RobotsDisallowed):
        http.get("https://blocked.example/page", check_robots=True)


def test_huggingface_papers_collector(router):
    router.add(r"huggingface\.co/api/daily_papers", httpx.Response(200, json=[
        {"paper": {"id": "2412.00001", "title": "Great VLM", "summary": "We present...", "upvotes": 50},
         "publishedAt": "2026-12-10T12:00:00.000Z"},
        {"paper": {"id": "2412.00002", "title": "Meh paper", "summary": "x", "upvotes": 2},
         "publishedAt": "2026-12-10T12:00:00.000Z"},
    ]))
    src = Source(name="HF", type="huggingface_papers", params={"min_upvotes": 10})
    [res] = SourceManager([src], make_http(router)).collect_all(NOW)
    assert [a.url for a in res.articles] == ["https://huggingface.co/papers/2412.00001"]


def test_html_links_collector(router):
    router.add(r"robots\.txt", httpx.Response(404))
    router.add(r"anthropic\.example/news$", httpx.Response(200, text="""
      <a href="/news/claude-new-model"><h3>Introducing a new Claude model for agents</h3></a>
      <a href="/news/claude-new-model">Read more</a>
      <a href="/news/announcements">Announcements</a>
      <a href="/careers">Careers at the company</a>"""))
    src = Source(name="A", type="html_links", url="https://anthropic.example/news",
                 params={"link_pattern": r"^/news/[a-z0-9-]+$"})
    [res] = SourceManager([src], make_http(router)).collect_all(NOW)
    assert [(a.title, a.url) for a in res.articles] == [
        ("Introducing a new Claude model for agents", "https://anthropic.example/news/claude-new-model")
    ]


def test_failing_source_does_not_stop_others(router):
    router.add(r"bad\.example", httpx.Response(503))
    router.add(r"good\.example", httpx.Response(200, text=rss([
        {"title": "PyTorch 3.0 released", "link": "https://pytorch.org/3", "date": hours_ago(1)}])))
    mgr = SourceManager(
        [Source(name="Bad", type="rss", url="https://bad.example/rss"),
         Source(name="Good", type="rss", url="https://good.example/rss")],
        make_http(router, retries=2),
    )
    bad, good = mgr.collect_all(NOW)
    assert not bad.ok and "503" in bad.error
    assert good.ok and len(good.articles) == 1
    assert sum("bad.example" in str(r.url) for r in router.requests) == 3  # 1 try + 2 retries


def test_retry_then_success(router):
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, json={"ok": True})

    router.add(r"flaky", flaky)
    assert make_http(router, retries=3).get("https://flaky.example/x").json() == {"ok": True}
    assert calls["n"] == 3


def test_extract_main_text_and_scraper(router):
    page = """<html><head><meta property="og:description" content="OG desc"></head><body>
      <nav>Menu items that are long enough to be kept if not removed by the nav filter</nav>
      <article><h1>Title</h1><p>NVIDIA today released TensorRT 11 with FP4 support and up to 2x faster inference.</p>
      <div class="newsletter"><p>Subscribe to our newsletter for more updates every single day!</p></div>
      <p>The release adds new kernels for Blackwell GPUs and a Python API for model compilation.</p></article>
      </body></html>"""
    text = extract_main_text(page)
    assert "TensorRT 11" in text and "Blackwell" in text
    assert "Subscribe" not in text and "Menu items" not in text

    router.add(r"robots\.txt", httpx.Response(404))
    router.add(r"news\.example/story", httpx.Response(200, text=page, headers={"content-type": "text/html"}))
    a = Article(title="t", url="https://news.example/story", source="s", description="short")
    ArticleScraper(make_http(router)).enrich(a)
    assert "FP4 support" in a.content


def test_shipped_sources_file_is_valid():
    from news_agent.config import PROJECT_ROOT

    sources = load_sources(PROJECT_ROOT / "config" / "sources.yaml")
    assert len(sources) >= 15
    assert {s.type for s in sources} >= {"rss", "hackernews", "github_search", "github_trending", "huggingface_papers", "html_links"}
    assert len({s.name for s in sources}) == len(sources)
    json.dumps([s.params for s in sources])  # params are plain data
