from __future__ import annotations

import logging
import sys
from typing import Optional

from loguru import logger as _logger


class _InterceptHandler(logging.Handler):
    """Route standard logging records to Loguru.

    This lets existing `logging` calls in the codebase flow through Loguru's
    sinks and formatting without changing call sites.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = _logger.level(record.levelname).name
        except Exception:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        # Walk past logging internals so Loguru reports the original caller
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back  # type: ignore[assignment]
            depth += 1

        _logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def setup_logging(
    level: str | int = "INFO",
    *,
    serialize: bool = False,
    backtrace: bool = False,
    diagnose: bool = False,
    format: Optional[str] = None,
) -> "_logger":
    """Configure Loguru as the unified logger at the given level.

    - Replaces default Loguru handlers with one stderr sink at `level`.
    - Bridges stdlib `logging` to Loguru so existing calls are honored.

    Returns the configured Loguru `logger`.
    """

    # Default compact, informative format
    fmt = (
        format
        or "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )

    # Reset and configure Loguru's sink
    _logger.remove()
    _logger.add(
        sys.stderr,
        level=level,
        serialize=serialize,
        backtrace=backtrace,
        diagnose=diagnose,
        format=fmt,
    )

    # Bridge stdlib logging to Loguru
    logging.root.handlers = [_InterceptHandler()]
    try:
        numeric_level = (
            level
            if isinstance(level, int)
            else getattr(logging, str(level).upper(), logging.INFO)
        )
    except Exception:
        numeric_level = logging.INFO
    logging.root.setLevel(numeric_level)

    # Ensure child loggers propagate to root
    for name in list(logging.root.manager.loggerDict.keys()):
        logger_obj = logging.getLogger(name)
        logger_obj.handlers = []
        logger_obj.propagate = True

    return _logger


def get_logger() -> "_logger":
    """Return the Loguru logger for convenience."""
    return _logger


# Public alias for convenient import: `from trueskill_ep.logging_utils import logger`
logger = _logger

