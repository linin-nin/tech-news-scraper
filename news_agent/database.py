"""SQLite persistence (via SQLAlchemy): articles, runs, deliveries and source health."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator

from sqlalchemy import (
    JSON, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, create_engine, event, func, or_, select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.types import TypeDecorator

from .models import Article


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator):
    """Store aware datetimes as UTC; SQLite drops tzinfo, so restore it on load."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value


class Base(DeclarativeBase):
    pass


class ArticleRecord(Base):
    __tablename__ = "articles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url_key: Mapped[str] = mapped_column(String(600), unique=True, index=True)
    url: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(200), index=True)
    published_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    first_seen_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    heuristic_score: Mapped[float] = mapped_column(Float, default=0.0)
    priority_score: Mapped[float] = mapped_column(Float, default=0.0)
    # new -> processed (evaluated in a completed run) | delivered
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)
    status_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    delivered_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True, index=True)
    summary_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("runs.id"), nullable=True)


class RunRecord(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    briefing_date: Mapped[str] = mapped_column(String(10), index=True)
    trigger: Mapped[str] = mapped_column(String(20), default="manual")
    status: Mapped[str] = mapped_column(String(20), default="running")  # running|success|skipped|failed
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class DeliveryRecord(Base):
    __tablename__ = "deliveries"
    __table_args__ = (UniqueConstraint("briefing_date", "chat_id", name="uq_delivery_date_chat"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    briefing_date: Mapped[str] = mapped_column(String(10), index=True)
    chat_id: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending|sent|failed
    chunks_json: Mapped[str] = mapped_column(Text)
    chunks_sent: Mapped[int] = mapped_column(Integer, default=0)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    sent_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    article_ids: Mapped[list] = mapped_column(JSON, default=list)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("runs.id"), nullable=True)

    @property
    def chunks(self) -> list[str]:
        return json.loads(self.chunks_json)


class SourceState(Base):
    __tablename__ = "source_state"

    name: Mapped[str] = mapped_column(String(200), primary_key=True)
    first_crawled_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_success_at: Mapped[datetime | None] = mapped_column(UTCDateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    consecutive_failures: Mapped[int] = mapped_column(Integer, default=0)
    last_item_count: Mapped[int] = mapped_column(Integer, default=0)


class Database:
    def __init__(self, url: str):
        connect_args = {"check_same_thread": False, "timeout": 30} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=connect_args, future=True)
        if url.startswith("sqlite"):
            @event.listens_for(self.engine, "connect")
            def _sqlite_pragmas(dbapi_conn, _):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA foreign_keys=ON")
                cur.close()
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self._sessions()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    # ----------------------------------------------------------------- runs
    def start_run(self, briefing_date: str, trigger: str) -> int:
        with self.session() as s:
            run = RunRecord(briefing_date=briefing_date, trigger=trigger)
            s.add(run)
            s.flush()
            return run.id

    def finish_run(self, run_id: int, status: str, stats: dict, error: str | None = None) -> None:
        with self.session() as s:
            run = s.get(RunRecord, run_id)
            run.status = status
            run.stats = stats
            run.error = error
            run.finished_at = utcnow()

    def recent_runs(self, limit: int = 10) -> list[RunRecord]:
        with self.session() as s:
            return list(s.scalars(select(RunRecord).order_by(RunRecord.id.desc()).limit(limit)))

    # ------------------------------------------------------------- sources
    def known_sources(self) -> set[str]:
        with self.session() as s:
            return set(s.scalars(select(SourceState.name)))

    def record_source_result(self, name: str, ok: bool, count: int, error: str | None) -> None:
        with self.session() as s:
            state = s.get(SourceState, name)
            if state is None:
                state = SourceState(name=name, consecutive_failures=0)
                s.add(state)
            if ok:
                state.last_success_at = utcnow()
                state.consecutive_failures = 0
                state.last_error = None
                state.last_item_count = count
            else:
                state.consecutive_failures = (state.consecutive_failures or 0) + 1
                state.last_error = error

    def source_states(self) -> dict[str, SourceState]:
        with self.session() as s:
            return {st.name: st for st in s.scalars(select(SourceState))}

    # ------------------------------------------------------------ articles
    def existing_status(self, url_keys: list[str]) -> dict[str, str]:
        """Map url_key -> status for keys already stored."""
        out: dict[str, str] = {}
        with self.session() as s:
            for i in range(0, len(url_keys), 500):
                chunk = url_keys[i : i + 500]
                for key, status in s.execute(
                    select(ArticleRecord.url_key, ArticleRecord.status).where(ArticleRecord.url_key.in_(chunk))
                ):
                    out[key] = status
        return out

    def save_articles(self, articles: list[Article], run_id: int, status: str = "new", reason: str | None = None) -> None:
        """Insert new articles; update scores/category for ones already stored (never downgrade status)."""
        if not articles:
            return
        with self.session() as s:
            keys = [a.url_key for a in articles]
            existing = {
                r.url_key: r for r in s.scalars(select(ArticleRecord).where(ArticleRecord.url_key.in_(keys)))
            }
            for art in articles:
                rec = existing.get(art.url_key)
                if rec is None:
                    rec = ArticleRecord(
                        url_key=art.url_key,
                        url=art.url,
                        title=art.title[:1000],
                        source=art.source,
                        published_at=art.published_at,
                        description=art.description[:2000],
                        status=status,
                        status_reason=reason,
                        run_id=run_id,
                    )
                    s.add(rec)
                    existing[art.url_key] = rec
                rec.category = art.category
                rec.heuristic_score = art.heuristic_score
                rec.priority_score = art.priority_score
            s.flush()
            for art in articles:
                art.db_id = existing[art.url_key].id

    def mark_processed(self, run_id: int) -> int:
        """Mark all still-'new' articles from a completed run as processed."""
        with self.session() as s:
            recs = s.scalars(select(ArticleRecord).where(ArticleRecord.status == "new", ArticleRecord.run_id == run_id))
            n = 0
            for rec in recs:
                rec.status = "processed"
                n += 1
            return n

    def mark_delivered(self, article_ids: list[int], summaries: dict[int, dict] | None = None) -> None:
        now = utcnow()
        with self.session() as s:
            for rec in s.scalars(select(ArticleRecord).where(ArticleRecord.id.in_(article_ids))):
                rec.status = "delivered"
                rec.delivered_at = now
                if summaries and rec.id in summaries:
                    rec.summary_json = json.dumps(summaries[rec.id], ensure_ascii=False)

    def set_status(self, article_ids: list[int], status: str, run_id: int | None = None) -> None:
        with self.session() as s:
            for rec in s.scalars(select(ArticleRecord).where(ArticleRecord.id.in_(article_ids))):
                if rec.status == "delivered":
                    continue  # never downgrade
                rec.status = status
                if run_id is not None:
                    rec.run_id = run_id

    def get_articles(self, article_ids: list[int]) -> list[ArticleRecord]:
        with self.session() as s:
            return list(s.scalars(select(ArticleRecord).where(ArticleRecord.id.in_(article_ids))))

    def candidates_of_run(self, run_id: int) -> list[ArticleRecord]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(ArticleRecord)
                    .where(ArticleRecord.run_id == run_id, ArticleRecord.status.in_(("candidate", "delivered")))
                    .order_by(ArticleRecord.heuristic_score.desc())
                )
            )

    def latest_run(self, trigger: str, statuses: tuple[str, ...] | None = None) -> RunRecord | None:
        with self.session() as s:
            q = select(RunRecord).where(RunRecord.trigger == trigger)
            if statuses:
                q = q.where(RunRecord.status.in_(statuses))
            return s.scalar(q.order_by(RunRecord.id.desc()).limit(1))

    def retire_candidates_of_finished_runs(self) -> int:
        """Candidates offered in a batch whose briefing was delivered, but not picked, become processed."""
        with self.session() as s:
            done = select(RunRecord.id).where(RunRecord.status == "delivered")
            n = 0
            for rec in s.scalars(
                select(ArticleRecord).where(ArticleRecord.status == "candidate", ArticleRecord.run_id.in_(done))
            ):
                rec.status = "processed"
                n += 1
            return n

    def latest_delivered(self, limit: int = 15) -> list[ArticleRecord]:
        """Stories from the most recent delivery day."""
        with self.session() as s:
            last = s.scalar(select(func.max(ArticleRecord.delivered_at)))
            if last is None:
                return []
            since = last - timedelta(hours=12)
            return list(
                s.scalars(
                    select(ArticleRecord)
                    .where(ArticleRecord.status == "delivered", ArticleRecord.delivered_at >= since)
                    .order_by(ArticleRecord.priority_score.desc())
                    .limit(limit)
                )
            )

    def recently_delivered_titles(self, days: int) -> list[str]:
        since = utcnow() - timedelta(days=days)
        with self.session() as s:
            return list(
                s.scalars(
                    select(ArticleRecord.title)
                    .where(ArticleRecord.status == "delivered", ArticleRecord.delivered_at >= since)
                    .order_by(ArticleRecord.delivered_at.desc())
                )
            )

    def search_articles(self, query: str, limit: int = 20, days: int = 3650) -> list[ArticleRecord]:
        """Simple title search - groundwork for `/search` bot commands and a dashboard."""
        with self.session() as s:
            return list(
                s.scalars(
                    select(ArticleRecord)
                    .where(
                        or_(ArticleRecord.title.ilike(f"%{query}%"), ArticleRecord.description.ilike(f"%{query}%")),
                        ArticleRecord.first_seen_at >= utcnow() - timedelta(days=days),
                    )
                    .order_by(ArticleRecord.first_seen_at.desc())
                    .limit(limit)
                )
            )

    # ---------------------------------------------------------- deliveries
    def get_delivery(self, briefing_date: str, chat_id: str) -> DeliveryRecord | None:
        with self.session() as s:
            return s.scalar(
                select(DeliveryRecord).where(
                    DeliveryRecord.briefing_date == briefing_date, DeliveryRecord.chat_id == chat_id
                )
            )

    def get_delivery_by_id(self, delivery_id: int) -> DeliveryRecord | None:
        with self.session() as s:
            return s.get(DeliveryRecord, delivery_id)

    def create_delivery(
        self, briefing_date: str, chat_id: str, chunks: list[str], article_ids: list[int], run_id: int
    ) -> DeliveryRecord:
        with self.session() as s:
            rec = DeliveryRecord(
                briefing_date=briefing_date,
                chat_id=chat_id,
                chunks_json=json.dumps(chunks, ensure_ascii=False),
                article_ids=article_ids,
                run_id=run_id,
                status="pending",
                chunks_sent=0,
                attempts=0,
            )
            s.add(rec)
            s.flush()
            return rec

    def delete_delivery(self, delivery_id: int) -> None:
        with self.session() as s:
            rec = s.get(DeliveryRecord, delivery_id)
            if rec:
                s.delete(rec)

    def update_delivery(self, delivery_id: int, **fields) -> None:
        with self.session() as s:
            rec = s.get(DeliveryRecord, delivery_id)
            for k, v in fields.items():
                setattr(rec, k, v)

    def recent_deliveries(self, limit: int = 10) -> list[DeliveryRecord]:
        with self.session() as s:
            return list(s.scalars(select(DeliveryRecord).order_by(DeliveryRecord.id.desc()).limit(limit)))
