"""Application configuration loaded from environment variables / `.env`."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw is not None else default
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass
class Settings:
    # --- Telegram ---------------------------------------------------------
    telegram_bot_token: str | None = None
    telegram_chat_ids: list[str] = field(default_factory=list)

    # --- LLM --------------------------------------------------------------
    llm_provider: str = "anthropic"  # anthropic | openai | none
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "medium"  # low | medium | high | xhigh | max (Anthropic only)
    llm_refusal_fallback: bool = True
    llm_timeout: float = 180.0
    openai_base_url: str | None = None

    # --- Storage & logging -----------------------------------------------
    database_url: str = ""
    data_dir: Path = PROJECT_ROOT / "data"
    log_dir: Path = PROJECT_ROOT / "logs"
    log_level: str = "INFO"

    # --- Schedule ---------------------------------------------------------
    timezone: str = "Asia/Phnom_Penh"
    schedule_hour: int = 8
    schedule_minute: int = 0
    catch_up_hours: int = 4  # run a missed briefing on startup if within N hours

    # --- Sources & HTTP --------------------------------------------------
    sources_file: Path = PROJECT_ROOT / "config" / "sources.yaml"
    http_timeout: float = 20.0
    http_retries: int = 3
    per_host_delay: float = 1.0
    user_agent: str = "TechNewsResearchAgent/1.0 (personal news digest; RSS reader)"
    respect_robots: bool = True
    github_token: str | None = None
    max_workers: int = 8

    # --- Processing -------------------------------------------------------
    lookback_hours: int = 30
    candidate_pool: int = 40
    max_stories: int = 10
    min_priority_score: float = 55.0
    max_per_category: int = 4
    fetch_article_content: bool = True
    use_playwright: bool = False
    article_max_chars: int = 6000
    recent_delivered_days: int = 7

    @property
    def telegram_configured(self) -> bool:
        return bool(self.telegram_bot_token and self.telegram_chat_ids)

    @classmethod
    def load(cls, env_file: str | Path | None = None) -> "Settings":
        load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

        data_dir = _resolve_path(_env("DATA_DIR", "data"))
        chat_ids = [c.strip() for c in (_env("TELEGRAM_CHAT_ID", "") or "").split(",") if c.strip()]
        settings = cls(
            telegram_bot_token=_env("TELEGRAM_BOT_TOKEN"),
            telegram_chat_ids=chat_ids,
            llm_provider=(_env("LLM_PROVIDER", "anthropic") or "anthropic").lower(),
            llm_model=_env("LLM_MODEL", "claude-opus-5-5"),
            llm_effort=(_env("LLM_EFFORT", "medium") or "medium").lower(),
            llm_refusal_fallback=_env_bool("LLM_REFUSAL_FALLBACK", True),
            llm_timeout=_env_float("LLM_TIMEOUT", 180.0),
            openai_base_url=_env("OPENAI_BASE_URL"),
            database_url=_env("DATABASE_URL", f"sqlite:///{data_dir / 'news_agent.db'}"),
            data_dir=data_dir,
            log_dir=_resolve_path(_env("LOG_DIR", "logs")),
            log_level=(_env("LOG_LEVEL", "INFO") or "INFO").upper(),
            timezone=_env("TIMEZONE", "Asia/Phnom_Penh"),
            schedule_hour=_env_int("SCHEDULE_HOUR", 8),
            schedule_minute=_env_int("SCHEDULE_MINUTE", 0),
            catch_up_hours=_env_int("CATCH_UP_HOURS", 4),
            sources_file=_resolve_path(_env("SOURCES_FILE", "config/sources.yaml")),
            http_timeout=_env_float("HTTP_TIMEOUT", 20.0),
            http_retries=_env_int("HTTP_RETRIES", 3),
            per_host_delay=_env_float("PER_HOST_DELAY", 1.0),
            user_agent=_env("USER_AGENT", cls.user_agent),
            respect_robots=_env_bool("RESPECT_ROBOTS", True),
            github_token=_env("GITHUB_TOKEN"),
            max_workers=_env_int("MAX_WORKERS", 8),
            lookback_hours=_env_int("LOOKBACK_HOURS", 30),
            candidate_pool=_env_int("CANDIDATE_POOL", 40),
            max_stories=_env_int("MAX_STORIES", 10),
            min_priority_score=_env_float("MIN_PRIORITY_SCORE", 55.0),
            max_per_category=_env_int("MAX_PER_CATEGORY", 4),
            fetch_article_content=_env_bool("FETCH_ARTICLE_CONTENT", True),
            use_playwright=_env_bool("USE_PLAYWRIGHT", False),
            article_max_chars=_env_int("ARTICLE_MAX_CHARS", 6000),
            recent_delivered_days=_env_int("RECENT_DELIVERED_DAYS", 7),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.llm_provider not in {"anthropic", "openai", "none"}:
            raise ValueError("LLM_PROVIDER must be one of: anthropic, openai, none")
        if self.llm_effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError("LLM_EFFORT must be one of: low, medium, high, xhigh, max")
        if not (0 <= self.schedule_hour <= 23 and 0 <= self.schedule_minute <= 59):
            raise ValueError("SCHEDULE_HOUR/SCHEDULE_MINUTE out of range")
        if self.max_stories < 1:
            raise ValueError("MAX_STORIES must be >= 1")

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
