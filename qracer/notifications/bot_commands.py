"""Telegram bot-command dispatch — the inbound side of ``qracer serve``.

Extracted from ``Server`` so the daemon tick loop and the bot's request/reply UI
are separate concerns. ``Server`` composes a :class:`BotCommandHandler` and forwards
polled commands to :meth:`dispatch`; the ``/status`` reply is provided by a callback
(uptime and channel state live on the Server).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from qracer.alerts import AlertCondition, AlertStore
from qracer.memory.fact_store import FactStore
from qracer.notifications.telegram_poller import BotCommand
from qracer.tasks import TaskActionType, TaskStore
from qracer.watchlist import Watchlist


class BotCommandHandler:
    """Routes an inbound :class:`BotCommand` to a reply string."""

    def __init__(
        self,
        alert_store: AlertStore,
        task_store: TaskStore,
        status_provider: Callable[[], str],
        *,
        watchlist: Watchlist | None = None,
        fact_store: FactStore | None = None,
        query_handler: Callable[[str], Awaitable[str]] | None = None,
    ) -> None:
        self._alert_store = alert_store
        self._task_store = task_store
        self._status_provider = status_provider
        self._watchlist = watchlist
        self._fact_store = fact_store
        self._query_handler = query_handler

    def dispatch(self, command: BotCommand) -> str:
        """Route a command to its handler; handlers return the reply text."""
        action = command.action
        if action in {"help", "start"}:
            return self._cmd_help()
        if action == "status":
            return self._status_provider()
        if action == "alerts":
            return self._cmd_alerts()
        if action == "alert":
            return self._cmd_create_alert(command.args)
        if action == "tasks":
            return self._cmd_tasks()
        if action == "schedule":
            return self._cmd_schedule(command.args)
        if action == "briefing":
            return self._cmd_briefing()
        if action == "watchlist":
            return self._cmd_watchlist()
        if action == "thesis":
            return self._cmd_thesis(command.args)
        if action in {"analyze", "portfolio"}:
            return (
                f"/{action} is not supported in bot mode yet — "
                "use the qracer CLI on the host. Try /help."
            )
        return f"Unknown command: /{action}. Try /help."

    async def handle_query(self, text: str) -> str:
        """Route a free-text query to the conversation engine."""
        if self._query_handler is None:
            return "Conversational queries are not enabled. Try /help for available commands."
        try:
            return await self._query_handler(text)
        except Exception as exc:
            return f"Error processing query: {exc}"

    @staticmethod
    def _cmd_help() -> str:
        return (
            "qracer bot commands:\n"
            "/status — server status and uptime\n"
            "/alerts — list active price alerts\n"
            "/alert TICKER above|below PRICE — create a price alert\n"
            "/tasks — list scheduled tasks\n"
            "/schedule ACTION TICKER SCHEDULE — schedule a task\n"
            "    e.g. /schedule analyze AAPL every 1h\n"
            "/briefing — current watchlist briefing\n"
            "/watchlist — show watched tickers\n"
            "/thesis [TICKER] — show open trade theses\n"
            "/help — show this message\n"
            "\nYou can also send a plain message to ask a question."
        )

    def _cmd_alerts(self) -> str:
        alerts = self._alert_store.get_active()
        if not alerts:
            return "No active alerts."
        lines = ["Active alerts:"]
        for a in alerts:
            lines.append(f"  {a.id}  {a.describe()}")
        return "\n".join(lines)

    def _cmd_create_alert(self, args: list[str]) -> str:
        if len(args) < 3:
            return "Usage: /alert TICKER above|below PRICE  (e.g. /alert AAPL above 200)"
        ticker, condition_str, price_str = args[0], args[1].lower(), args[2]
        try:
            condition = AlertCondition(condition_str)
        except ValueError:
            return f"Unknown condition '{condition_str}'. Use 'above' or 'below'."
        if condition is AlertCondition.CHANGE_PCT:
            return "Use 'above' or 'below' from the bot — change_pct alerts need the CLI."
        try:
            threshold = float(price_str)
        except ValueError:
            return f"Invalid price '{price_str}' — must be a number."
        alert = self._alert_store.create(ticker, condition, threshold)
        return f"Created alert {alert.id}: {alert.describe()}"

    def _cmd_tasks(self) -> str:
        tasks = self._task_store.get_active()
        if not tasks:
            return "No scheduled tasks."
        lines = ["Scheduled tasks:"]
        for t in tasks:
            lines.append(f"  {t.id}  {t.describe()}")
        return "\n".join(lines)

    def _cmd_schedule(self, args: list[str]) -> str:
        if len(args) < 3:
            return (
                "Usage: /schedule ACTION TICKER SCHEDULE\n"
                "  ACTION: analyze | news_scan | portfolio_snapshot\n"
                "  e.g. /schedule analyze AAPL every 1h"
            )
        action_str = args[0].lower()
        ticker = args[1].upper()
        schedule_spec = " ".join(args[2:])
        try:
            action_type = TaskActionType(action_str)
        except ValueError:
            valid = ", ".join(t.value for t in TaskActionType)
            return f"Unknown action '{action_str}'. Valid: {valid}"
        try:
            task = self._task_store.create(action_type, {"ticker": ticker}, schedule_spec)
        except ValueError as exc:
            return f"Invalid schedule: {exc}"
        return f"Scheduled task {task.id}: {task.describe()}"

    def _cmd_briefing(self) -> str:
        """Return a quick watchlist + theses overview."""
        lines: list[str] = ["Briefing"]
        has_content = False

        if self._watchlist and self._watchlist.tickers:
            lines.append(f"\nWatchlist ({len(self._watchlist)}):")
            for t in self._watchlist.tickers:
                lines.append(f"  {t}")
            has_content = True

        alerts = self._alert_store.get_active()
        if alerts:
            lines.append(f"\nActive Alerts ({len(alerts)}):")
            for a in alerts:
                lines.append(f"  {a.describe()}")
            has_content = True

        tasks = self._task_store.get_active()
        if tasks:
            lines.append(f"\nScheduled Tasks ({len(tasks)}):")
            for t in tasks:
                lines.append(f"  {t.describe()}")
            has_content = True

        if self._fact_store is not None:
            theses = self._fact_store.get_open_theses()
            if theses:
                lines.append(f"\nOpen Theses ({len(theses)}):")
                for t in theses[:5]:
                    entry_mid = (t.entry_zone_low + t.entry_zone_high) / 2
                    direction = "LONG" if t.target_price > entry_mid else "SHORT"
                    line = (
                        f"  {direction} {t.ticker}: conviction {t.conviction}/10,"
                        f" target ${t.target_price:.2f}"
                    )
                    lines.append(line)
                if len(theses) > 5:
                    lines.append(f"  ... and {len(theses) - 5} more")
                has_content = True

        if not has_content:
            return "Nothing to report. Add tickers to your watchlist or create alerts."

        return "\n".join(lines)

    def _cmd_watchlist(self) -> str:
        if self._watchlist is None:
            return "Watchlist is not configured."
        tickers = self._watchlist.tickers
        if not tickers:
            return "Watchlist is empty. Add tickers with the CLI: qracer watch add AAPL"
        lines = [f"Watchlist ({len(tickers)}):"]
        for t in tickers:
            lines.append(f"  {t}")
        return "\n".join(lines)

    def _cmd_thesis(self, args: list[str]) -> str:
        if self._fact_store is None:
            return "Fact store is not configured."
        ticker_filter = [a.upper() for a in args] if args else None
        theses = self._fact_store.get_open_theses(tickers=ticker_filter)
        if not theses:
            if ticker_filter:
                return f"No open theses for {', '.join(ticker_filter)}."
            return "No open theses."
        lines = [f"Open Theses ({len(theses)}):"]
        for t in theses[:10]:
            entry_mid = (t.entry_zone_low + t.entry_zone_high) / 2
            direction = "LONG" if t.target_price > entry_mid else "SHORT"
            line = f"  #{t.id} {direction} {t.ticker}: conviction {t.conviction}/10"
            line += (
                f"\n    Entry ${t.entry_zone_low:.2f}-${t.entry_zone_high:.2f},"
                f" target ${t.target_price:.2f}, stop ${t.stop_loss:.2f}"
            )
            if t.catalyst:
                line += f"\n    Catalyst: {t.catalyst}"
                if t.catalyst_date:
                    line += f" ({t.catalyst_date})"
            lines.append(line)
        if len(theses) > 10:
            lines.append(f"  ... and {len(theses) - 10} more")
        return "\n".join(lines)


__all__ = ["BotCommandHandler"]
