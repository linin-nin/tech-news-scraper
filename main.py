#!/usr/bin/env python3
"""AI Tech News Research Agent - command-line entry point.

Commands:
  run            collect, process and send today's briefing once
  schedule       run as a daemon; sends the briefing daily at SCHEDULE_HOUR:SCHEDULE_MINUTE (TIMEZONE)
  resume         retry unfinished Telegram deliveries for today
  sources        list sources (add --check to test each one live)
  test-telegram  send a test message to the configured chat(s)
  test-llm       make a tiny LLM call to verify credentials/model
  status         show recent runs, deliveries and source health
  search         search stored article titles

Hermes Agent mode (see hermes/README.md):
  hermes-collect collect + pre-rank candidates and print them for a Hermes cron job's pre-run script
  mcp            serve the news database to Hermes as an MCP server (stdio)
"""

from __future__ import annotations

import argparse
import logging
import sys

from news_agent.config import Settings
from news_agent.logging_setup import setup_logging
from news_agent.pipeline import NewsAgent
from news_agent.telegram_bot import TelegramError, strip_html

logger = logging.getLogger("news_agent")


def cmd_run(agent: NewsAgent, args) -> int:
    outcome = agent.run(dry_run=args.dry_run, force=args.force, trigger="manual")
    if args.dry_run or args.print:
        for i, msg in enumerate(outcome.messages, 1):
            print(f"\n----- Telegram message {i}/{len(outcome.messages)} ({len(msg)} chars) -----")
            print(strip_html(msg) if not args.html else msg)
    print(f"\nResult: {outcome.status} - {outcome.message}")
    if outcome.stats:
        print(f"Stats: {outcome.stats}")
    return 0 if outcome.status in {"success", "skipped", "dry_run"} else 1


def cmd_resume(agent: NewsAgent, args) -> int:
    outcome = agent.resume_pending()
    print(f"{outcome.status}: {outcome.message}")
    return 0 if outcome.status in {"success", "skipped"} else 1


def cmd_schedule(agent: NewsAgent, settings: Settings) -> int:
    from news_agent.scheduler import run_scheduler

    run_scheduler(settings, agent)
    return 0


def cmd_sources(agent: NewsAgent, args) -> int:
    states = agent.db.source_states()
    failures = 0
    for src in agent.sources.sources:
        line = f"{'✓' if src.enabled else '✗'} {src.name:<38} {src.type:<18} weight={src.weight:<4}"
        if args.check and src.enabled:
            result = agent.sources.collect_source(src)
            line += f"  {'OK' if result.ok else 'FAIL'} {len(result.articles):>3} items"
            if result.error:
                line += f"  ({result.error[:120]})"
                failures += 1
        elif src.name in states:
            st = states[src.name]
            line += f"  last_ok={st.last_success_at:%Y-%m-%d %H:%M}" if st.last_success_at else "  never succeeded"
            if st.consecutive_failures:
                line += f"  failures={st.consecutive_failures}"
        print(line)
    return 1 if failures else 0


def cmd_test_telegram(agent: NewsAgent, settings: Settings) -> int:
    if not settings.telegram_configured:
        print("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env first.")
        return 1
    try:
        me = agent.telegram.get_me()
        print(f"Bot: @{me.get('username')}")
        for chat in settings.telegram_chat_ids:
            agent.telegram.send_message(chat, "✅ <b>AI Tech News Agent</b> test message: delivery works.")
            print(f"Sent test message to {chat}")
    except TelegramError as exc:
        print(f"Telegram error: {exc}")
        return 1
    return 0


def cmd_status(agent: NewsAgent) -> int:
    print("Recent runs:")
    for run in agent.db.recent_runs(10):
        print(
            f"  #{run.id:<4} {run.started_at:%Y-%m-%d %H:%M}Z  {run.trigger:<14} {run.status:<8} "
            f"selected={run.stats.get('selected', '-')} collected={run.stats.get('collected', '-')}"
            + (f"  error={run.error[:80]}" if run.error else "")
        )
    print("Recent deliveries:")
    for d in agent.db.recent_deliveries(10):
        print(f"  {d.briefing_date} chat={d.chat_id} {d.status} parts={d.chunks_sent}/{len(d.chunks)} attempts={d.attempts}")
    print("Unhealthy sources:")
    bad = [s for s in agent.db.source_states().values() if s.consecutive_failures]
    for s in bad:
        print(f"  {s.name}: {s.consecutive_failures} consecutive failures - {s.last_error}")
    if not bad:
        print("  none")
    return 0


def cmd_search(agent: NewsAgent, args) -> int:
    for rec in agent.db.search_articles(args.query, args.limit):
        print(f"[{rec.status:<9}] {rec.first_seen_at:%Y-%m-%d} {rec.source}: {rec.title}\n            {rec.url}")
    return 0


def cmd_hermes_collect(agent: NewsAgent) -> int:
    from news_agent.hermes_bridge import HermesBridge

    # stdout is injected into the Hermes prompt verbatim; logs go to stderr and the log file.
    print(HermesBridge(agent).collect())
    return 0


def cmd_mcp(agent: NewsAgent) -> int:
    from news_agent.hermes_bridge import HermesBridge
    from news_agent.mcp_server import serve

    serve(HermesBridge(agent))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI Tech News Research Agent")
    p.add_argument("--env-file", help="path to .env (default: project .env)")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the full pipeline once")
    run.add_argument("--dry-run", action="store_true", help="do everything except send/store; print the briefing")
    run.add_argument("--force", action="store_true", help="send even if today's briefing was already delivered")
    run.add_argument("--no-llm", action="store_true", help="skip the LLM (heuristic ranking, extractive summaries)")
    run.add_argument("--print", action="store_true", help="also print the messages")
    run.add_argument("--html", action="store_true", help="print raw Telegram HTML instead of plain text")

    sub.add_parser("schedule", help="run as a daily scheduler daemon")
    sub.add_parser("resume", help="retry unfinished deliveries for today")
    src = sub.add_parser("sources", help="list configured sources")
    src.add_argument("--check", action="store_true", help="fetch each source now and report")
    sub.add_parser("test-telegram", help="send a Telegram test message")
    sub.add_parser("test-llm", help="verify LLM configuration")
    sub.add_parser("status", help="recent runs, deliveries and source health")
    se = sub.add_parser("search", help="search stored article titles")
    se.add_argument("query")
    se.add_argument("--limit", type=int, default=20)
    sub.add_parser("hermes-collect", help="print today's candidates for a Hermes Agent cron job")
    sub.add_parser("mcp", help="run the MCP server for Hermes Agent (stdio)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.load(args.env_file)
    setup_logging(settings.log_dir, settings.log_level)
    # In Hermes mode the Hermes model does the reasoning; this process needs no LLM of its own.
    use_llm = not getattr(args, "no_llm", False) and args.command not in {"hermes-collect", "mcp"}
    agent = NewsAgent.from_settings(settings, use_llm=use_llm)
    try:
        if args.command == "run":
            return cmd_run(agent, args)
        if args.command == "schedule":
            return cmd_schedule(agent, settings)
        if args.command == "resume":
            return cmd_resume(agent, args)
        if args.command == "sources":
            return cmd_sources(agent, args)
        if args.command == "test-telegram":
            return cmd_test_telegram(agent, settings)
        if args.command == "test-llm":
            print(agent.check_llm())
            return 0
        if args.command == "status":
            return cmd_status(agent)
        if args.command == "search":
            return cmd_search(agent, args)
        if args.command == "hermes-collect":
            return cmd_hermes_collect(agent)
        if args.command == "mcp":
            return cmd_mcp(agent)
    finally:
        agent.close()
    return 2


if __name__ == "__main__":
    sys.exit(main())
