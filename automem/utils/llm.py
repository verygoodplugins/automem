"""Output limits for the two chat completion calls on the memory write path."""

import logging
import os

logger = logging.getLogger(__name__)


def output_budget(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value > 0:
        return value
    logger.warning("%s must be a positive integer, using %d", name, default)
    return default
