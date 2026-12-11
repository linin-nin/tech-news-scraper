"""Logging configuration: console + rotating log files."""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

_CONFIGURED = False


def setup_logging(log_dir: Path, level: str = "INFO") -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    root = logging.getLogger()
    root.setLevel(level)

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    main_file = logging.handlers.RotatingFileHandler(
        log_dir / "news_agent.log", maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    main_file.setFormatter(fmt)
    root.addHandler(main_file)

    error_file = logging.handlers.RotatingFileHandler(
        log_dir / "errors.log", maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    error_file.setLevel(logging.WARNING)
    error_file.setFormatter(fmt)
    root.addHandler(error_file)

    # Third-party libraries are noisy at INFO.
    for noisy in ("httpx", "httpcore", "httpx2", "apscheduler.executors", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True
