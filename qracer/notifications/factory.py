"""Factory for building a NotificationRegistry from QracerConfig credentials.

Usage::

    from qracer.config.loader import load_config
    from qracer.notifications.factory import build_notification_registry

    config = load_config()
    registry = build_notification_registry(config.credentials)
"""

from __future__ import annotations

import logging

from qracer.config.models import TelegramConfig
from qracer.notifications.registry import NotificationRegistry
from qracer.notifications.telegram_adapter import TelegramAdapter
from qracer.notifications.telegram_poller import TelegramBotPoller

logger = logging.getLogger(__name__)


def _resolve_bot_token(
    telegram_config: TelegramConfig | None,
    credentials: dict[str, str],
) -> str:
    """Resolve the bot token from config or credentials, config wins."""
    if telegram_config and telegram_config.bot_token:
        return telegram_config.bot_token
    return credentials.get("TELEGRAM_BOT_TOKEN", "")


def _resolve_chat_ids(
    telegram_config: TelegramConfig | None,
    credentials: dict[str, str],
) -> list[str]:
    """Resolve allowed chat IDs from config or credentials."""
    if telegram_config and telegram_config.allowed_chat_ids:
        return telegram_config.allowed_chat_ids
    chat_id = credentials.get("TELEGRAM_CHAT_ID", "")
    return [chat_id] if chat_id else []


def build_notification_registry(
    credentials: dict[str, str],
    telegram_config: TelegramConfig | None = None,
) -> NotificationRegistry:
    """Create a :class:`NotificationRegistry` with channels enabled by credentials.

    Currently supports:
    - **Telegram**: requires ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID``.
    """
    registry = NotificationRegistry()

    bot_token = _resolve_bot_token(telegram_config, credentials)
    chat_ids = _resolve_chat_ids(telegram_config, credentials)

    if bot_token and chat_ids:
        adapter = TelegramAdapter(bot_token=bot_token, chat_id=chat_ids[0])
        registry.register("telegram", adapter)
        logger.info("Telegram notification channel registered")
    else:
        logger.debug(
            "Telegram credentials not found — skipping Telegram channel "
            "(set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in credentials.env)"
        )

    return registry


def build_telegram_poller(
    credentials: dict[str, str],
    telegram_config: TelegramConfig | None = None,
    *,
    timeout: int = 1,
) -> TelegramBotPoller | None:
    """Build a :class:`TelegramBotPoller` if Telegram credentials are present.

    Returns ``None`` when ``TELEGRAM_BOT_TOKEN`` or ``TELEGRAM_CHAT_ID`` are
    missing — callers should treat this as "no inbound bot integration".

    The default ``timeout=1`` keeps the long-poll short enough to coexist
    with the 1-second :class:`~qracer.server.Server` tick; standalone
    callers can pass a larger value (e.g. 30) for true long-polling.
    """
    bot_token = _resolve_bot_token(telegram_config, credentials)
    chat_ids = _resolve_chat_ids(telegram_config, credentials)
    if not bot_token or not chat_ids:
        return None
    poller = TelegramBotPoller(
        bot_token=bot_token,
        chat_id=chat_ids[0],
        allowed_chat_ids=chat_ids,
        timeout=timeout,
    )
    logger.info("Telegram bot command poller initialised")
    return poller
