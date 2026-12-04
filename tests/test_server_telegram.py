"""Tests for Server's Telegram integration — query routing, rate limiting, message handling."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from qracer.notifications.telegram_poller import BotCommand, IncomingMessage
from qracer.server import Server


def _make_monitor(triggered=None):
    monitor = MagicMock()
    monitor.should_check.return_value = False
    monitor.check = AsyncMock(return_value=triggered or [])
    return monitor


def _make_executor(results=None):
    executor = MagicMock()
    executor.should_check.return_value = False
    executor.check = AsyncMock(return_value=results or [])
    return executor


def _make_poller():
    poller = MagicMock()
    poller.poll_messages = AsyncMock(return_value=[])
    poller.send_reply = AsyncMock(return_value=True)
    poller.chat_id = "999"
    poller.allowed_chat_ids = {"999"}
    return poller


class TestServerQueryRouting:
    async def test_free_text_routed_to_query_handler(self):
        query_handler = AsyncMock(return_value="AAPL is at $185")
        poller = _make_poller()
        poller.poll_messages = AsyncMock(
            return_value=[
                IncomingMessage(chat_id="999", text="What is AAPL?", command=None),
            ]
        )
        server = Server(
            _make_monitor(),
            _make_executor(),
            telegram_poller=poller,
            query_handler=query_handler,
        )

        await server._tick()

        query_handler.assert_awaited_once_with("What is AAPL?")
        poller.send_reply.assert_awaited_once()
        assert "185" in poller.send_reply.await_args[0][0]

    async def test_free_text_without_handler_replies_not_enabled(self):
        poller = _make_poller()
        poller.poll_messages = AsyncMock(
            return_value=[
                IncomingMessage(chat_id="999", text="Hello", command=None),
            ]
        )
        server = Server(
            _make_monitor(),
            _make_executor(),
            telegram_poller=poller,
        )

        await server._tick()

        poller.send_reply.assert_awaited_once()
        assert "not enabled" in poller.send_reply.await_args[0][0].lower()

    async def test_command_still_dispatched_normally(self):
        poller = _make_poller()
        poller.poll_messages = AsyncMock(
            return_value=[
                IncomingMessage(
                    chat_id="999",
                    text="/status",
                    command=BotCommand(action="status", args=[], raw_text="/status"),
                ),
            ]
        )
        server = Server(
            _make_monitor(),
            _make_executor(),
            telegram_poller=poller,
        )

        await server._tick()

        poller.send_reply.assert_awaited_once()
        assert "qracer status" in poller.send_reply.await_args[0][0]

    async def test_mixed_messages_dispatched_correctly(self):
        query_handler = AsyncMock(return_value="Answer")
        poller = _make_poller()
        poller.poll_messages = AsyncMock(
            return_value=[
                IncomingMessage(
                    chat_id="999",
                    text="/status",
                    command=BotCommand(action="status", args=[], raw_text="/status"),
                ),
                IncomingMessage(chat_id="999", text="query me", command=None),
            ]
        )
        server = Server(
            _make_monitor(),
            _make_executor(),
            telegram_poller=poller,
            query_handler=query_handler,
        )

        await server._tick()

        assert poller.send_reply.await_count == 2
        replies = [call[0][0] for call in poller.send_reply.await_args_list]
        assert any("qracer status" in r for r in replies)
        assert any("Answer" in r for r in replies)


class TestServerRateLimiting:
    async def test_rate_limiter_drops_excess_replies(self):
        poller = _make_poller()
        messages = [
            IncomingMessage(
                chat_id="999",
                text="/status",
                command=BotCommand(action="status", args=[], raw_text="/status"),
            )
            for _ in range(5)
        ]
        poller.poll_messages = AsyncMock(return_value=messages)
        server = Server(
            _make_monitor(),
            _make_executor(),
            telegram_poller=poller,
            rate_limit_per_minute=3,
        )

        await server._tick()

        assert poller.send_reply.await_count == 3

    async def test_rate_limiter_per_chat(self):
        poller = _make_poller()
        messages = [
            IncomingMessage(
                chat_id="100",
                text="/status",
                command=BotCommand(action="status", args=[], raw_text="/status"),
            ),
            IncomingMessage(
                chat_id="200",
                text="/status",
                command=BotCommand(action="status", args=[], raw_text="/status"),
            ),
        ]
        poller.poll_messages = AsyncMock(return_value=messages)
        server = Server(
            _make_monitor(),
            _make_executor(),
            telegram_poller=poller,
            rate_limit_per_minute=1,
        )

        await server._tick()

        assert poller.send_reply.await_count == 2


class TestServerChatIdRouting:
    async def test_reply_sent_to_originating_chat(self):
        poller = _make_poller()
        poller.poll_messages = AsyncMock(
            return_value=[
                IncomingMessage(
                    chat_id="456",
                    text="/status",
                    command=BotCommand(action="status", args=[], raw_text="/status"),
                ),
            ]
        )
        server = Server(
            _make_monitor(),
            _make_executor(),
            telegram_poller=poller,
        )

        await server._tick()

        poller.send_reply.assert_awaited_once()
        _, kwargs = poller.send_reply.await_args
        assert kwargs.get("chat_id") == "456"
