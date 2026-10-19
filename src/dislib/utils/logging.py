"""Console logging setup — one helper so every script logs the same way."""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"


def get_logger(name: str = "dis", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger that writes to stdout.

    Idempotent: calling twice with the same name does not add duplicate handlers.

    Args:
        name: Logger name.
        level: Logging level.

    Returns:
        The configured :class:`logging.Logger`.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        logger.addHandler(handler)
        logger.propagate = False
    return logger
