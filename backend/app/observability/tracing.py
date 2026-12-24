from __future__ import annotations

import logging
from typing import Any
from app.config import Settings

logger = logging.getLogger(__name__)


def get_langfuse_handler(settings: Settings) -> Any | None:
    """Create a Langfuse callback handler if credentials are configured.

    Returns None gracefully when Langfuse keys are absent so local runs work
    without external dependencies.
    """
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return None

    try:
        from langfuse.callback import CallbackHandler

        return CallbackHandler(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception as exc:  # pragma: no cover - optional integration
        logger.warning("Langfuse initialization skipped: %s", exc)
        return None
