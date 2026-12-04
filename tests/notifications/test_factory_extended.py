"""Tests for the factory with TelegramConfig support."""

from __future__ import annotations

from qracer.config.models import TelegramConfig
from qracer.notifications.factory import (
    build_notification_registry,
    build_telegram_poller,
)


class TestFactoryWithTelegramConfig:
    def test_config_bot_token_overrides_credentials(self):
        cfg = TelegramConfig(enabled=True, bot_token="config-tok", allowed_chat_ids=["111"])
        creds = {"TELEGRAM_BOT_TOKEN": "cred-tok", "TELEGRAM_CHAT_ID": "222"}
        reg = build_notification_registry(creds, telegram_config=cfg)
        assert "telegram" in reg.channels

    def test_config_chat_ids_override_credentials(self):
        cfg = TelegramConfig(enabled=True, bot_token="tok", allowed_chat_ids=["100", "200"])
        poller = build_telegram_poller({}, telegram_config=cfg)
        assert poller is not None
        assert poller.allowed_chat_ids == {"100", "200"}

    def test_falls_back_to_credentials(self):
        cfg = TelegramConfig(enabled=True)
        creds = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "999"}
        poller = build_telegram_poller(creds, telegram_config=cfg)
        assert poller is not None
        assert poller.chat_id == "999"

    def test_returns_none_without_token(self):
        cfg = TelegramConfig(enabled=True, allowed_chat_ids=["100"])
        poller = build_telegram_poller({}, telegram_config=cfg)
        assert poller is None

    def test_returns_none_without_chat_ids(self):
        cfg = TelegramConfig(enabled=True, bot_token="tok")
        poller = build_telegram_poller({}, telegram_config=cfg)
        assert poller is None

    def test_backward_compat_no_config(self):
        creds = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}
        reg = build_notification_registry(creds)
        assert "telegram" in reg.channels

    def test_backward_compat_no_config_poller(self):
        creds = {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}
        poller = build_telegram_poller(creds)
        assert poller is not None
        assert poller.chat_id == "123"
