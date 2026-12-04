"""Tests for the BotCommandHandler — new /briefing, /watchlist, /thesis commands
and conversational query routing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from qracer.alerts import Alert, AlertCondition, AlertStore
from qracer.notifications.bot_commands import BotCommandHandler
from qracer.notifications.telegram_poller import BotCommand
from qracer.tasks import TaskStore


def _make_handler(
    *,
    alerts: list | None = None,
    tasks: list | None = None,
    watchlist=None,
    fact_store=None,
    query_handler=None,
):
    alert_store = MagicMock(spec=AlertStore)
    alert_store.get_active.return_value = alerts or []
    task_store = MagicMock(spec=TaskStore)
    task_store.get_active.return_value = tasks or []
    return BotCommandHandler(
        alert_store,
        task_store,
        lambda: "qracer status\n  uptime: 1m\n  notifications: telegram\n  autonomous: on",
        watchlist=watchlist,
        fact_store=fact_store,
        query_handler=query_handler,
    )


def _make_alert(id_: str = "a1", ticker: str = "AAPL", threshold: float = 200.0) -> Alert:
    return Alert(
        id=id_,
        ticker=ticker,
        condition=AlertCondition.ABOVE,
        threshold=threshold,
        created_at="2026-01-01T00:00:00+00:00",
        active=True,
    )


def _make_thesis(
    *,
    id_: int = 1,
    ticker: str = "AAPL",
    target: float = 250.0,
    entry_low: float = 180.0,
    entry_high: float = 190.0,
    stop: float = 170.0,
    conviction: int = 7,
    catalyst: str = "earnings",
    catalyst_date: str | None = "2026-Q2",
):
    thesis = MagicMock()
    thesis.id = id_
    thesis.ticker = ticker
    thesis.entry_zone_low = entry_low
    thesis.entry_zone_high = entry_high
    thesis.target_price = target
    thesis.stop_loss = stop
    thesis.risk_reward_ratio = 2.5
    thesis.conviction = conviction
    thesis.catalyst = catalyst
    thesis.catalyst_date = catalyst_date
    thesis.summary = f"Bullish on {ticker}"
    return thesis


class TestBotCommandHelp:
    def test_help_includes_new_commands(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("help", [], "/help"))
        assert "/briefing" in result
        assert "/watchlist" in result
        assert "/thesis" in result
        assert "plain message" in result.lower()

    def test_start_aliases_help(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("start", [], "/start"))
        assert "/briefing" in result


class TestBotCommandBriefing:
    def test_briefing_empty(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("briefing", [], "/briefing"))
        assert "Nothing to report" in result

    def test_briefing_with_watchlist(self):
        wl = MagicMock()
        wl.tickers = ["AAPL", "TSLA"]
        wl.__len__ = lambda self: 2
        handler = _make_handler(watchlist=wl)
        result = handler.dispatch(BotCommand("briefing", [], "/briefing"))
        assert "Watchlist (2)" in result
        assert "AAPL" in result
        assert "TSLA" in result

    def test_briefing_with_alerts(self):
        handler = _make_handler(alerts=[_make_alert()])
        result = handler.dispatch(BotCommand("briefing", [], "/briefing"))
        assert "Active Alerts" in result

    def test_briefing_with_theses(self):
        fs = MagicMock()
        fs.get_open_theses.return_value = [_make_thesis()]
        handler = _make_handler(fact_store=fs)
        result = handler.dispatch(BotCommand("briefing", [], "/briefing"))
        assert "Open Theses" in result
        assert "LONG AAPL" in result

    def test_briefing_truncates_theses(self):
        fs = MagicMock()
        fs.get_open_theses.return_value = [_make_thesis(id_=i) for i in range(8)]
        handler = _make_handler(fact_store=fs)
        result = handler.dispatch(BotCommand("briefing", [], "/briefing"))
        assert "and 3 more" in result


class TestBotCommandWatchlist:
    def test_watchlist_not_configured(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("watchlist", [], "/watchlist"))
        assert "not configured" in result

    def test_watchlist_empty(self):
        wl = MagicMock()
        wl.tickers = []
        handler = _make_handler(watchlist=wl)
        result = handler.dispatch(BotCommand("watchlist", [], "/watchlist"))
        assert "empty" in result.lower()

    def test_watchlist_with_tickers(self):
        wl = MagicMock()
        wl.tickers = ["AAPL", "MSFT", "GOOG"]
        handler = _make_handler(watchlist=wl)
        result = handler.dispatch(BotCommand("watchlist", [], "/watchlist"))
        assert "Watchlist (3)" in result
        assert "AAPL" in result
        assert "GOOG" in result


class TestBotCommandThesis:
    def test_thesis_no_factstore(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("thesis", [], "/thesis"))
        assert "not configured" in result

    def test_thesis_no_open(self):
        fs = MagicMock()
        fs.get_open_theses.return_value = []
        handler = _make_handler(fact_store=fs)
        result = handler.dispatch(BotCommand("thesis", [], "/thesis"))
        assert "No open theses" in result

    def test_thesis_with_ticker_filter(self):
        fs = MagicMock()
        fs.get_open_theses.return_value = []
        handler = _make_handler(fact_store=fs)
        result = handler.dispatch(BotCommand("thesis", ["AAPL"], "/thesis AAPL"))
        fs.get_open_theses.assert_called_once_with(tickers=["AAPL"])
        assert "No open theses for AAPL" in result

    def test_thesis_shows_details(self):
        fs = MagicMock()
        t = _make_thesis()
        fs.get_open_theses.return_value = [t]
        handler = _make_handler(fact_store=fs)
        result = handler.dispatch(BotCommand("thesis", [], "/thesis"))
        assert "#1 LONG AAPL" in result
        assert "conviction 7/10" in result
        assert "Entry $180.00-$190.00" in result
        assert "target $250.00" in result
        assert "Catalyst: earnings" in result
        assert "(2026-Q2)" in result

    def test_thesis_truncates_long_list(self):
        fs = MagicMock()
        fs.get_open_theses.return_value = [_make_thesis(id_=i) for i in range(12)]
        handler = _make_handler(fact_store=fs)
        result = handler.dispatch(BotCommand("thesis", [], "/thesis"))
        assert "and 2 more" in result


class TestBotCommandQuery:
    async def test_query_routes_to_handler(self):
        query_handler = AsyncMock(return_value="AAPL is at $185.50")
        handler = _make_handler(query_handler=query_handler)
        result = await handler.handle_query("What is AAPL's price?")
        assert "185.50" in result
        query_handler.assert_awaited_once_with("What is AAPL's price?")

    async def test_query_no_handler(self):
        handler = _make_handler()
        result = await handler.handle_query("What is AAPL?")
        assert "not enabled" in result.lower()

    async def test_query_handler_exception(self):
        query_handler = AsyncMock(side_effect=RuntimeError("LLM down"))
        handler = _make_handler(query_handler=query_handler)
        result = await handler.handle_query("test")
        assert "Error processing query" in result
        assert "LLM down" in result


class TestBotCommandExisting:
    """Ensure existing commands still work after the refactor."""

    def test_status(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("status", [], "/status"))
        assert "qracer status" in result

    def test_alerts_empty(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("alerts", [], "/alerts"))
        assert "No active alerts" in result

    def test_tasks_empty(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("tasks", [], "/tasks"))
        assert "No scheduled tasks" in result

    def test_unknown_command(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("nope", [], "/nope"))
        assert "Unknown command" in result

    def test_analyze_not_supported(self):
        handler = _make_handler()
        result = handler.dispatch(BotCommand("analyze", [], "/analyze"))
        assert "not supported" in result
