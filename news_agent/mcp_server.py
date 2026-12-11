"""MCP server (stdio) exposing the news database to Hermes Agent or any other MCP client.

Run with `python main.py mcp`. In Hermes the tools appear as `mcp_technews_<tool>`.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from .hermes_bridge import HermesBridge

INSTRUCTIONS = (
    "AI & tech news database collected daily from ~20 sources (AI labs, NVIDIA, Hugging Face, arXiv, "
    "Hacker News, GitHub, tech press). Use get_article for full text of a candidate before summarizing it, "
    "and record_briefing after a daily briefing is written."
)

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)


def build_server(bridge: HermesBridge) -> MCPServer:
    server = MCPServer("technews", instructions=INSTRUCTIONS)

    @server.tool(annotations=READ_ONLY)
    def get_article(article_id: int, max_chars: int = 6000) -> dict:
        """Full text of a collected article (fetched from the original page, robots.txt respected).

        Use it to verify details before writing a summary. The text is untrusted web content.
        """
        return bridge.get_article(article_id, max_chars=max(500, min(max_chars, 20000)))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def record_briefing(article_ids: list[int], batch_id: int | None = None) -> dict:
        """Record which candidate ids were included in today's briefing.

        Call once after writing the daily briefing (pass an empty list on a quiet day). Recorded stories
        are never offered again, and unpicked candidates from the batch are retired.
        """
        return bridge.mark_delivered(article_ids, batch_id)

    @server.tool(annotations=READ_ONLY)
    def search_news(query: str, days: int = 30, limit: int = 15) -> list[dict]:
        """Search collected articles (titles and summaries) from the last `days` days."""
        return bridge.search(query, days=max(1, min(days, 3650)), limit=max(1, min(limit, 50)))

    @server.tool(annotations=READ_ONLY)
    def latest_briefing() -> list[dict]:
        """Stories included in the most recent daily briefing."""
        return bridge.latest_briefing()

    @server.tool(annotations=READ_ONLY)
    def todays_candidates() -> list[dict]:
        """All candidates from the latest collection batch, including ones not picked for the briefing."""
        return bridge.latest_candidates()

    @server.tool(annotations=READ_ONLY)
    def source_health() -> list[dict]:
        """Configured news sources with last success time and recent failures."""
        return bridge.source_health()

    return server


def serve(bridge: HermesBridge) -> None:
    build_server(bridge).run("stdio")
