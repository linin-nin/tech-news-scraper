"""End-to-end briefing pipeline: collect -> filter -> dedupe -> rank -> scrape -> summarize -> deliver."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from zoneinfo import ZoneInfo

from .ai_summarizer import summarize
from .config import Settings
from .database import Database
from .deduplicator import canonical_url, deduplicate, drop_previously_delivered
from .http_client import HttpClient
from .llm import LLMClient, LLMError, create_llm
from .models import Article, Briefing
from .news_filter import filter_articles
from .news_ranker import rank_and_select
from .scraper import ArticleScraper
from .source_manager import SourceManager, load_sources
from .telegram_bot import TelegramClient, TelegramError, format_briefing, split_messages

logger = logging.getLogger(__name__)

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None


@contextmanager
def run_lock(path: Path) -> Iterator[bool]:
    """Process-level lock so the timer, the daemon and manual runs never overlap."""
    if fcntl is None:
        yield True
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "w")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        fh.write(str(os.getpid()))
        fh.flush()
        yield True
        fcntl.flock(fh, fcntl.LOCK_UN)
    finally:
        fh.close()


@dataclass
class RunOutcome:
    status: str  # success | skipped | failed | dry_run | partial
    message: str = ""
    briefing: Briefing | None = None
    messages: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class NewsAgent:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        http: HttpClient,
        source_manager: SourceManager,
        llm: LLMClient | None,
        telegram: TelegramClient | None,
        scraper: ArticleScraper | None = None,
    ):
        self.settings = settings
        self.db = db
        self.http = http
        self.sources = source_manager
        self.llm = llm
        self.telegram = telegram
        self.scraper = scraper or ArticleScraper(http, settings.article_max_chars, settings.use_playwright)
        self.tz = ZoneInfo(settings.timezone)

    # ------------------------------------------------------------------ factory
    @classmethod
    def from_settings(cls, settings: Settings, *, use_llm: bool = True) -> "NewsAgent":
        settings.ensure_dirs()
        db = Database(settings.database_url)
        db.create_all()
        http = HttpClient(
            settings.user_agent,
            timeout=settings.http_timeout,
            retries=settings.http_retries,
            per_host_delay=settings.per_host_delay,
            respect_robots=settings.respect_robots,
        )
        sources = load_sources(settings.sources_file)
        for s in sources:
            if s.type == "hackernews":
                s.params.setdefault("lookback_hours", settings.lookback_hours)
        manager = SourceManager(sources, http, github_token=settings.github_token, max_workers=settings.max_workers)
        llm = None
        if use_llm:
            try:
                llm = create_llm(settings)
            except Exception as exc:  # misconfigured provider must not stop the briefing
                logger.error("Could not initialise LLM provider %s: %s", settings.llm_provider, exc)
        telegram = TelegramClient(settings.telegram_bot_token) if settings.telegram_bot_token else None
        return cls(settings, db, http, manager, llm, telegram)

    def close(self) -> None:
        self.http.close()
        if self.telegram:
            self.telegram.close()

    # ------------------------------------------------------------------ helpers
    def local_now(self, now: datetime | None = None) -> datetime:
        return (now or datetime.now(timezone.utc)).astimezone(self.tz)

    def briefing_date(self, now: datetime | None = None) -> str:
        return self.local_now(now).date().isoformat()

    def delivery_state(self, briefing_date: str) -> dict[str, str]:
        """chat_id -> status ('missing' if no delivery record)."""
        out = {}
        for chat in self.settings.telegram_chat_ids:
            rec = self.db.get_delivery(briefing_date, chat)
            out[chat] = rec.status if rec else "missing"
        return out

    def is_delivered(self, briefing_date: str) -> bool:
        state = self.delivery_state(briefing_date)
        return bool(state) and all(s == "sent" for s in state.values())

    # ------------------------------------------------------------------ delivery
    def _send_delivery(self, delivery_id: int) -> bool:
        rec = self.db.get_delivery_by_id(delivery_id)
        chunks, sent, chat_id, attempts = rec.chunks, rec.chunks_sent, rec.chat_id, rec.attempts
        if self.telegram is None:
            self.db.update_delivery(delivery_id, status="failed", last_error="Telegram not configured", attempts=attempts + 1)
            return False
        for idx in range(sent, len(chunks)):
            try:
                self.telegram.send_message(chat_id, chunks[idx])
            except TelegramError as exc:
                logger.error("Delivery to chat %s failed at part %d/%d: %s", chat_id, idx + 1, len(chunks), exc)
                self.db.update_delivery(delivery_id, status="failed", last_error=str(exc)[:1000], attempts=attempts + 1)
                return False
            self.db.update_delivery(delivery_id, chunks_sent=idx + 1)
        self.db.update_delivery(
            delivery_id, status="sent", sent_at=datetime.now(timezone.utc), last_error=None, attempts=attempts + 1
        )
        logger.info("Briefing delivered to chat %s (%d message(s))", chat_id, len(chunks))
        return True

    def _finalize_delivered(self, article_ids: list[int], run_id: int | None, summaries: dict[int, dict] | None = None) -> None:
        if article_ids:
            self.db.mark_delivered(article_ids, summaries)
        if run_id is not None:
            self.db.mark_processed(run_id)

    def resume_pending(self, now: datetime | None = None) -> RunOutcome:
        """Retry unfinished Telegram deliveries for today's briefing (no re-collection)."""
        date = self.briefing_date(now)
        pending = []
        for chat in self.settings.telegram_chat_ids:
            rec = self.db.get_delivery(date, chat)
            if rec and rec.status != "sent":
                pending.append(rec)
        if not pending:
            return RunOutcome("skipped", "No pending deliveries")
        ok = all([self._send_delivery(rec.id) for rec in pending])
        if ok and self.is_delivered(date):
            rec = pending[0]
            self._finalize_delivered(rec.article_ids, rec.run_id)
            return RunOutcome("success", f"Resumed delivery for {date}")
        return RunOutcome("failed", "Some deliveries are still failing")

    # ------------------------------------------------------------------ main run
    def run(self, *, dry_run: bool = False, force: bool = False, trigger: str = "manual", now: datetime | None = None) -> RunOutcome:
        with run_lock(self.settings.data_dir / "news_agent.lock") as acquired:
            if not acquired:
                logger.warning("Another run is in progress; skipping")
                return RunOutcome("skipped", "Another run is in progress")
            return self._run(dry_run=dry_run, force=force, trigger=trigger, now=now)

    def _run(self, *, dry_run: bool, force: bool, trigger: str, now: datetime | None) -> RunOutcome:
        now = now or datetime.now(timezone.utc)
        date = self.briefing_date(now)

        if not dry_run:
            if not self.settings.telegram_configured:
                return RunOutcome("failed", "Telegram is not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID)")
            state = self.delivery_state(date)
            if force:
                for chat in self.settings.telegram_chat_ids:
                    rec = self.db.get_delivery(date, chat)
                    if rec:
                        self.db.delete_delivery(rec.id)
            elif all(s == "sent" for s in state.values()):
                logger.info("Briefing for %s already delivered; skipping (use --force to resend)", date)
                return RunOutcome("skipped", f"Briefing for {date} already delivered")
            elif any(s in ("pending", "failed") for s in state.values()):
                logger.info("Unfinished delivery for %s found; resuming instead of regenerating", date)
                resumed = self.resume_pending(now)
                if "missing" not in state.values():
                    return resumed
                # Some chats were never attempted: fall through and build the briefing for them.

        run_id = self.db.start_run(date, trigger if not dry_run else f"{trigger}-dry")
        stats: dict = {"briefing_date": date}
        try:
            outcome = self._pipeline(run_id, now, date, stats, dry_run)
        except Exception as exc:
            logger.exception("Run %d failed", run_id)
            self.db.finish_run(run_id, "failed", stats, error=f"{type(exc).__name__}: {exc}")
            return RunOutcome("failed", str(exc), stats=stats)
        self.db.finish_run(run_id, outcome.status, stats, error=None if outcome.status != "failed" else outcome.message)
        logger.info("Run %d finished: %s %s", run_id, outcome.status, stats)
        return outcome

    def gather(
        self, now: datetime, stats: dict, *, record_sources: bool = True, eligible_statuses: tuple[str, ...] = ("new",)
    ) -> tuple[list[Article], list[Article], list[Article], list[str]]:
        """Collect, drop already-processed items, filter and de-duplicate.

        Returns (deduplicated candidates, fresh articles to persist, baseline articles, recent delivered titles).
        Shared by the standalone pipeline and the Hermes Agent bridge.
        """
        s = self.settings
        known_sources = self.db.known_sources()

        # 1. Collect -------------------------------------------------------------
        results = self.sources.collect_all(now)
        articles: list[Article] = []
        baseline: list[Article] = []
        for r in results:
            if record_sources:
                self.db.record_source_result(r.source.name, r.ok, len(r.articles), r.error)
            for art in r.articles:
                art.url_key = canonical_url(art.url)
                # Undated items from a source we have never crawled are its back catalogue:
                # record them as seen without announcing them.
                if art.published_at is None and r.source.name not in known_sources:
                    baseline.append(art)
                else:
                    articles.append(art)
        stats.update(
            sources_ok=sum(r.ok for r in results),
            sources_failed=[r.source.name for r in results if not r.ok],
            collected=len(articles) + len(baseline),
            baseline=len(baseline),
        )
        if results and not any(r.ok for r in results):
            raise RuntimeError("All sources failed; check network connectivity")

        # 2. Skip already-processed items (keep 'new' ones left by a failed run) ---
        # Same-URL items from different sources are kept here and merged by the deduplicator,
        # so e.g. Hacker News points attach to the official announcement.
        existing = self.db.existing_status(list({a.url_key for a in articles}))
        fresh = [a for a in articles if existing.get(a.url_key, "new") in eligible_statuses]
        stats["new"] = len(fresh)

        # 3. Filter -----------------------------------------------------------------
        require_kw = {src.name for src in self.sources.sources if src.require_keywords}
        kept, fstats = filter_articles(fresh, now, s.lookback_hours, require_kw)
        stats["filter"] = fstats.as_dict()

        # 4. Deduplicate (within run, then against recent deliveries) --------------
        deduped = deduplicate(kept)
        recent_titles = self.db.recently_delivered_titles(s.recent_delivered_days)
        deduped, repeats = drop_previously_delivered(deduped, recent_titles)
        stats.update(after_dedupe=len(deduped), repeats_dropped=len(repeats))

        return deduped, fresh, baseline, recent_titles

    def _pipeline(self, run_id: int, now: datetime, date: str, stats: dict, dry_run: bool) -> RunOutcome:
        s = self.settings
        deduped, fresh, baseline, recent_titles = self.gather(now, stats, record_sources=not dry_run)

        # 5. Rank & select -----------------------------------------------------------
        selected, rank_info = rank_and_select(
            deduped,
            self.llm,
            now,
            lookback_hours=s.lookback_hours,
            pool_size=s.candidate_pool,
            max_stories=s.max_stories,
            min_score=s.min_priority_score,
            max_per_category=s.max_per_category,
            recently_delivered=recent_titles,
        )
        stats.update(rank_info)

        # 6. Fetch full article text for the selected stories -----------------------
        if selected and s.fetch_article_content:
            self.scraper.enrich_all(selected)

        # 7. Summarize --------------------------------------------------------------
        local = self.local_now(now)
        date_label = local.strftime("%A, %d %B %Y")
        overview, summaries, top, used_llm = summarize(self.llm, selected, date_label)
        stats["llm_summary"] = used_llm
        briefing = Briefing(
            date_label=date_label,
            briefing_date=date,
            overview=overview,
            stories=summaries,
            top_story_indices=top,
            quiet_day=not summaries,
            stats={"selected": len(summaries), "collected": stats["collected"], "sources_ok": stats["sources_ok"]},
        )
        messages = split_messages(format_briefing(briefing))
        stats["messages"] = len(messages)

        if dry_run:
            return RunOutcome("dry_run", "Dry run complete (nothing sent or stored)", briefing, messages, stats)

        # 8. Persist & deliver ------------------------------------------------------
        self.db.save_articles(baseline, run_id, status="processed", reason="baseline")
        self.db.save_articles(fresh, run_id)
        article_ids = [st.article.db_id for st in summaries if st.article.db_id is not None]
        summary_payload = {
            st.article.db_id: {k: v for k, v in asdict(st).items() if k != "article"} for st in summaries
        }

        delivered_all = True
        for chat in s.telegram_chat_ids:
            rec = self.db.get_delivery(date, chat)
            if rec and rec.status == "sent":
                continue
            if rec:  # stale pending record from an earlier partial run -> replace
                self.db.delete_delivery(rec.id)
            rec = self.db.create_delivery(date, chat, messages, article_ids, run_id)
            delivered_all &= self._send_delivery(rec.id)

        stats["delivered"] = delivered_all
        if delivered_all:
            self._finalize_delivered(article_ids, run_id, summary_payload)
            return RunOutcome("success", f"Briefing for {date} delivered", briefing, messages, stats)
        return RunOutcome("failed", "Telegram delivery failed; it will be retried", briefing, messages, stats)

    # ------------------------------------------------------------------ diagnostics
    def check_llm(self) -> str:
        if self.llm is None:
            return "LLM disabled (LLM_PROVIDER=none) or not initialised"
        try:
            out = self.llm.complete_json(
                "Reply with JSON only.",
                'Return {"ok": true}.',
                {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False},
                max_tokens=2000,
            )
            return f"LLM OK ({self.llm.name}): {out}"
        except LLMError as exc:
            return f"LLM check failed: {exc}"
