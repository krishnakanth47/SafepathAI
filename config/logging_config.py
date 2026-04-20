"""
SafePath AI — Logging Configuration
=====================================
Sets up structured, rotating-file logging for all system modules.
Import and call setup_logging() once at application startup.
"""

import logging
import logging.handlers
import sys
from pathlib import Path

def setup_logging(log_level: str = "INFO",
                  log_dir: str | None = None,
                  max_bytes: int = 5 * 1024 * 1024,
                  backup_count: int = 5) -> logging.Logger:
    """
    Configure root logger with:
      - Rotating file handler  → logs/safepath.log
      - Console (stdout) handler
    Returns the root SafePath logger.
    """
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)

    # Determine log directory
    if log_dir is None:
        log_dir = Path(__file__).resolve().parent.parent / "logs"
    else:
        log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "safepath.log"

    # Root logger
    root = logging.getLogger("safepath")
    root.setLevel(numeric_level)
    root.propagate = False          # Don't bubble to Python root logger

    if root.handlers:               # Avoid duplicate handlers on re-import
        return root

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # --- Rotating file handler ---
    fh = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    fh.setLevel(numeric_level)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    # --- Console handler ---
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(numeric_level)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    root.info("SafePath AI logging initialized → %s", log_file)
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the safepath namespace."""
    return logging.getLogger(f"safepath.{name}")
