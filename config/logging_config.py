"""
Logging configuration for RareOncoGraph.

Provides structured JSON logging for production and human-readable logging
for development, with automatic log rotation and level-based filtering.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

import orjson


class JSONFormatter(logging.Formatter):
    """Structured JSON log formatter for production environments."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info and record.exc_info[1]:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                "message": str(record.exc_info[1]),
                "traceback": self.formatException(record.exc_info),
            }
        if hasattr(record, "extra_data"):
            log_entry["data"] = record.extra_data
        return orjson.dumps(log_entry).decode("utf-8")


class ColorFormatter(logging.Formatter):
    """Colored console output for development environments."""

    COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{color}{record.levelname:8s}{self.RESET}"
        return super().format(record)


def configure_logging(
    level: str = "INFO",
    log_format: str = "json",
    log_file: Optional[Path] = None,
    log_dir: Optional[Path] = None,
) -> logging.Logger:
    """Configure the RareOncoGraph logging system.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_format: Format type ('json' for production, 'text' for development).
        log_file: Optional path to a log file.
        log_dir: Optional directory for log files (created if missing).

    Returns:
        The configured root logger for the rareoncograph namespace.
    """
    root_logger = logging.getLogger("rareoncograph")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    root_logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)

    if log_format == "json":
        console_handler.setFormatter(JSONFormatter())
    else:
        fmt = "%(asctime)s %(levelname)s [%(name)s:%(funcName)s:%(lineno)d] %(message)s"
        console_handler.setFormatter(ColorFormatter(fmt))

    root_logger.addHandler(console_handler)

    # File handler
    if log_file:
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / log_file.name if not log_file.is_absolute() else log_file

        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=50 * 1024 * 1024,  # 50MB
            backupCount=10,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(JSONFormatter())
        root_logger.addHandler(file_handler)

    # Suppress noisy third-party loggers
    for noisy in ["neo4j", "httpx", "httpcore", "urllib3", "asyncio"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Get a named logger under the rareoncograph namespace.

    Args:
        name: Logger name (typically __name__ from the calling module).

    Returns:
        A logger instance under rareoncograph.{name}.
    """
    if name.startswith("rareoncograph."):
        return logging.getLogger(name)
    return logging.getLogger(f"rareoncograph.{name}")
