"""Extended tests for TelegramBotPoller — multi-chat, IncomingMessage, poll_messages."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from qracer.notifications.telegram_poller import (
    BotCommand,
    IncomingMessage,
    TelegramBotPoller,
)


class TestPollerMultiChat:
    def test_accepts_multiple_chat_ids(self):
        poller = TelegramBotPoller(bot_token="tok", allowed_chat_ids=["100", "200"])
        assert poller.allowed_chat_ids == {"100", "200"}

    def test_chat_id_plus_allowed_merges(self):
        poller = TelegramBotPoller(bot_token="tok", chat_id="100", allowed_chat_ids=["200"])
        assert poller.allowed_chat_ids == {"100", "200"}
        assert poller.chat_id == "100"

    def test_no_chat_id_uses_first_allowed(self):
        poller = TelegramBotPoller(bot_token="tok", allowed_chat_ids=["300"])
        assert poller.chat_id == "300"

    def test_raises_on_no_chat_ids(self):
        with pytest.raises(ValueError, match="TELEGRAM_CHAT_ID"):
            TelegramBotPoller(bot_token="tok")

    def test_raises_on_empty_allowed(self):
        with pytest.raises(ValueError, match="TELEGRAM_CHAT_ID"):
            TelegramBotPoller(bot_token="tok", allowed_chat_ids=[])

    def test_backward_compat_single_chat_id(self):
        poller = TelegramBotPoller(bot_token="tok", chat_id="999")
        assert poller.chat_id == "999"
        assert poller.allowed_chat_ids == {"999"}


class TestPollMessages:
    @pytest.fixture
    def poller(self) -> TelegramBotPoller:
        return TelegramBotPoller(bot_token="tok", allowed_chat_ids=["100", "200"])

    async def test_returns_incoming_messages(self, poller: TelegramBotPoller):
        payload = {
            "ok": True,
            "result": [
                {
                    "update_id": 1,
                    "message": {
                        "chat": {"id": 100},
                        "text": "/help",
                    },
                },
                {
                    "update_id": 2,
                    "message": {
                        "chat": {"id": 100},
                        "text": "What is AAPL price?",
                    },
                },
            ],
        }
        body = json.dumps(payload).encode()
        resp = io.BytesIO(body)
        resp.status = 200  # type: ignore[attr-defined]
        target = "qracer.notifications.telegram_poller.urllib.request.urlopen"
        with patch(target, return_value=resp):
            messages = await poller.poll_messages()

        assert len(messages) == 2
        assert isinstance(messages[0], IncomingMessage)
        assert messages[0].chat_id == "100"
        assert messages[0].text == "/help"
        assert messages[0].command is not None
        assert messages[0].command.action == "help"

        assert messages[1].chat_id == "100"
        assert messages[1].text == "What is AAPL price?"
        assert messages[1].command is None

    async def test_filters_unauthorized_chat(self, poller: TelegramBotPoller):
        payload = {
            "ok": True,
            "result": [
                {
                    "update_id": 1,
                    "message": {
                        "chat": {"id": 999},
                        "text": "/help",
                    },
                },
            ],
        }
        body = json.dumps(payload).encode()
        resp = io.BytesIO(body)
        resp.status = 200  # type: ignore[attr-defined]
        target = "qracer.notifications.telegram_poller.urllib.request.urlopen"
        with patch(target, return_value=resp):
            messages = await poller.poll_messages()

        assert len(messages) == 0

    async def test_accepts_multiple_chats(self):
        poller = TelegramBotPoller(bot_token="tok", allowed_chat_ids=["100", "200"])
        payload = {
            "ok": True,
            "result": [
                {
                    "update_id": 1,
                    "message": {"chat": {"id": 100}, "text": "/help"},
                },
                {
                    "update_id": 2,
                    "message": {"chat": {"id": 200}, "text": "query"},
                },
            ],
        }
        body = json.dumps(payload).encode()
        resp = io.BytesIO(body)
        resp.status = 200  # type: ignore[attr-defined]
        target = "qracer.notifications.telegram_poller.urllib.request.urlopen"
        with patch(target, return_value=resp):
            messages = await poller.poll_messages()

        assert len(messages) == 2
        assert messages[0].chat_id == "100"
        assert messages[1].chat_id == "200"

    async def test_poll_still_returns_commands_only(self, poller: TelegramBotPoller):
        """The old .poll() method should still return only BotCommands."""
        payload = {
            "ok": True,
            "result": [
                {
                    "update_id": 1,
                    "message": {"chat": {"id": 100}, "text": "/help"},
                },
                {
                    "update_id": 2,
                    "message": {"chat": {"id": 100}, "text": "plain text"},
                },
            ],
        }
        body = json.dumps(payload).encode()
        resp = io.BytesIO(body)
        resp.status = 200  # type: ignore[attr-defined]
        target = "qracer.notifications.telegram_poller.urllib.request.urlopen"
        with patch(target, return_value=resp):
            commands = await poller.poll()

        assert len(commands) == 1
        assert commands[0].action == "help"


class TestSendReplyMultiChat:
    async def test_send_reply_to_specific_chat(self):
        poller = TelegramBotPoller(bot_token="tok", allowed_chat_ids=["100", "200"])
        resp = io.BytesIO(b'{"ok": true}')
        resp.status = 200  # type: ignore[attr-defined]
        target = "qracer.notifications.telegram_poller.urllib.request.urlopen"
        with patch(target, return_value=resp) as mock_open:
            result = await poller.send_reply("hello", chat_id="200")

        assert result is True
        call_args = mock_open.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        assert body["chat_id"] == "200"

    async def test_send_reply_default_chat(self):
        poller = TelegramBotPoller(bot_token="tok", chat_id="100", allowed_chat_ids=["100"])
        resp = io.BytesIO(b'{"ok": true}')
        resp.status = 200  # type: ignore[attr-defined]
        target = "qracer.notifications.telegram_poller.urllib.request.urlopen"
        with patch(target, return_value=resp) as mock_open:
            result = await poller.send_reply("hello")

        assert result is True
        call_args = mock_open.call_args
        req = call_args[0][0]
        body = json.loads(req.data.decode())
        assert body["chat_id"] == "100"
