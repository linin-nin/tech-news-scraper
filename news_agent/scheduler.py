"""Daily scheduling with APScheduler (long-running daemon mode)."""

from __future__ import annotations

import logging
import signal
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from .config import Settings
from .pipeline import NewsAgent

logger = logging.getLogger(__name__)


def daily_trigger(settings: Settings) -> CronTrigger:
    return CronTrigger(hour=settings.schedule_hour, minute=settings.schedule_minute, timezone=ZoneInfo(settings.timezone))


def scheduled_time_today(settings: Settings, now: datetime) -> datetime:
    local = now.astimezone(ZoneInfo(settings.timezone))
    return local.replace(hour=settings.schedule_hour, minute=settings.schedule_minute, second=0, microsecond=0)


def should_catch_up(settings: Settings, agent: NewsAgent, now: datetime | None = None) -> bool:
    """True if today's briefing time has passed recently and it has not been delivered yet
    (e.g. the server was down at 08:00)."""
    now = now or datetime.now(timezone.utc)
    sched = scheduled_time_today(settings, now)
    if not (sched <= now.astimezone(sched.tzinfo) <= sched + timedelta(hours=settings.catch_up_hours)):
        return False
    return not agent.is_delivered(agent.briefing_date(now))


def run_scheduler(settings: Settings, agent: NewsAgent) -> None:
    tz = ZoneInfo(settings.timezone)
    scheduler = BlockingScheduler(timezone=tz)

    def daily_job() -> None:
        try:
            outcome = agent.run(trigger="scheduled")
            logger.info("Scheduled run: %s - %s", outcome.status, outcome.message)
        except Exception:  # never let one failure kill the scheduler
            logger.exception("Scheduled run crashed")

    def retry_job() -> None:
        try:
            date = agent.briefing_date()
            state = agent.delivery_state(date)
            if any(s in ("pending", "failed") for s in state.values()):
                outcome = agent.resume_pending()
                logger.info("Delivery retry: %s - %s", outcome.status, outcome.message)
            elif "missing" in state.values() and should_catch_up(settings, agent):
                # Today's run failed before producing a briefing (e.g. network outage): try again.
                outcome = agent.run(trigger="retry")
                logger.info("Retry run: %s - %s", outcome.status, outcome.message)
        except Exception:
            logger.exception("Delivery retry crashed")

    scheduler.add_job(
        daily_job, daily_trigger(settings), id="daily_briefing",
        misfire_grace_time=3600, coalesce=True, max_instances=1, replace_existing=True,
    )
    scheduler.add_job(
        retry_job, IntervalTrigger(minutes=30, timezone=tz), id="delivery_retry",
        coalesce=True, max_instances=1, replace_existing=True,
    )

    if should_catch_up(settings, agent):
        logger.info("Today's briefing was missed; running catch-up now")
        scheduler.add_job(daily_job, id="catch_up", max_instances=1)

    def _shutdown(signum, _frame):
        logger.info("Received signal %s; shutting down scheduler", signum)
        scheduler.shutdown(wait=False)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    logger.info(
        "Scheduler started: daily briefing at %02d:%02d %s",
        settings.schedule_hour, settings.schedule_minute, settings.timezone,
    )
    try:
        scheduler.start()
    finally:
        agent.close()
