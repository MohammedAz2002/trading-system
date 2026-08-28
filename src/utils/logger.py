"""
Logging setup using loguru.
Provides structured, leveled logging to both console and rotating file.
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger


_configured = False


def setup_logging(level: str = "INFO", log_file: str = "logs/trading.log") -> None:
    """
    Configure loguru with console + rotating file sinks.
    Safe to call multiple times — reconfigures on subsequent calls.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Relative or absolute path to the log file.
    """
    global _configured

    # Ensure log directory exists
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    # Remove default loguru handler
    logger.remove()

    # Console sink — human-readable with colour
    logger.add(
        sys.stdout,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
        enqueue=True,
    )

    # File sink — JSON-structured for machine parsing, 10 MB rotation, 30-day retention
    logger.add(
        log_file,
        level="DEBUG",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
            "{name}:{function}:{line} | {message}"
        ),
        rotation="10 MB",
        retention="30 days",
        compression="zip",
        enqueue=True,
        backtrace=True,
        diagnose=True,
    )

    _configured = True
    logger.info(f"Logging initialised — level={level}, file={log_file}")


def get_logger(name: Optional[str] = None):
    """
    Return a loguru logger bound to the given name.
    Automatically sets up logging with defaults if not yet configured.

    Args:
        name: Module/component name used in log records.

    Returns:
        A loguru logger instance (with optional binding).
    """
    if not _configured:
        setup_logging()

    if name:
        return logger.bind(name=name)
    return logger
