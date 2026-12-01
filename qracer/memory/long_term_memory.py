"""MEMORY.md / BOOTSTRAP.md — cross-session long-term memory.

MEMORY.md is a structured Markdown file that persists curated knowledge
across sessions: active theses, user-defined watchpoints, and preferences.
It is auto-updated when FactStore theses change and can also be manually
edited.

BOOTSTRAP.md is a lightweight derivative loaded at session start and
injected into the conversation context so the LLM immediately knows the
user's current investment stance without an explicit prompt.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qracer.memory.fact_store import FactStore

logger = logging.getLogger(__name__)

_MEMORY_VERSION = 1

_BOOTSTRAP_HEADER = """\
# Session Context (auto-generated from MEMORY.md)

This is your current investment stance, loaded from long-term memory.
Use it as background context — do not repeat it verbatim to the user.
"""


class LongTermMemory:
    """Manages MEMORY.md and BOOTSTRAP.md under the qracer user directory.

    Usage::

        mem = LongTermMemory(Path("~/.qracer"))
        mem.refresh(fact_store)  # sync from FactStore
        bootstrap = mem.load_bootstrap()  # for injection into context
    """

    def __init__(self, user_dir: Path) -> None:
        self._user_dir = user_dir
        self._memory_path = user_dir / "MEMORY.md"
        self._bootstrap_path = user_dir / "BOOTSTRAP.md"

    @property
    def memory_path(self) -> Path:
        return self._memory_path

    @property
    def bootstrap_path(self) -> Path:
        return self._bootstrap_path

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(self) -> MemoryDocument:
        """Load MEMORY.md into a structured document."""
        if not self._memory_path.exists():
            return MemoryDocument()
        try:
            text = self._memory_path.read_text(encoding="utf-8")
            return _parse_memory(text)
        except Exception:
            logger.warning("Failed to parse MEMORY.md", exc_info=True)
            return MemoryDocument()

    def load_bootstrap(self) -> str | None:
        """Load BOOTSTRAP.md as a string for context injection.

        Returns ``None`` if no bootstrap exists or the file is empty.
        """
        if not self._bootstrap_path.exists():
            return None
        try:
            text = self._bootstrap_path.read_text(encoding="utf-8").strip()
            return text or None
        except OSError:
            logger.warning("Failed to read BOOTSTRAP.md", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Refresh / Save
    # ------------------------------------------------------------------

    def refresh(self, fact_store: "FactStore") -> MemoryDocument:
        """Sync MEMORY.md from the current FactStore state.

        Preserves manually curated sections (watchpoints, preferences)
        while replacing the auto-generated theses section.
        """
        doc = self.load()
        doc.active_theses = _theses_from_fact_store(fact_store)
        doc.updated_at = datetime.now()
        self.save(doc)
        self._write_bootstrap(doc)
        return doc

    def save(self, doc: "MemoryDocument") -> None:
        """Write a MemoryDocument to MEMORY.md."""
        self._user_dir.mkdir(parents=True, exist_ok=True)
        text = _render_memory(doc)
        self._memory_path.write_text(text, encoding="utf-8")

    def _write_bootstrap(self, doc: "MemoryDocument") -> None:
        """Generate BOOTSTRAP.md from the current memory document."""
        self._user_dir.mkdir(parents=True, exist_ok=True)
        text = _render_bootstrap(doc)
        self._bootstrap_path.write_text(text, encoding="utf-8")

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def show(self) -> str:
        """Return a human-readable display of the current memory state."""
        doc = self.load()
        if doc.is_empty():
            return "Long-term memory is empty. Run an analysis to populate it."
        return _render_memory(doc)


# ======================================================================
# Data model
# ======================================================================


class ThesisEntry:
    """A single thesis entry in MEMORY.md."""

    __slots__ = (
        "ticker",
        "direction",
        "conviction",
        "target",
        "stop",
        "catalyst",
        "catalyst_date",
        "summary",
        "session_id",
    )

    def __init__(
        self,
        ticker: str,
        direction: str = "LONG",
        conviction: int = 5,
        target: float = 0.0,
        stop: float = 0.0,
        catalyst: str = "",
        catalyst_date: str | None = None,
        summary: str = "",
        session_id: str = "",
    ) -> None:
        self.ticker = ticker
        self.direction = direction
        self.conviction = conviction
        self.target = target
        self.stop = stop
        self.catalyst = catalyst
        self.catalyst_date = catalyst_date
        self.summary = summary
        self.session_id = session_id

    def to_dict(self) -> dict:
        d: dict = {
            "ticker": self.ticker,
            "direction": self.direction,
            "conviction": self.conviction,
            "target": self.target,
            "stop": self.stop,
        }
        if self.catalyst:
            d["catalyst"] = self.catalyst
        if self.catalyst_date:
            d["catalyst_date"] = self.catalyst_date
        if self.summary:
            d["summary"] = self.summary
        if self.session_id:
            d["session_id"] = self.session_id
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "ThesisEntry":
        return cls(
            ticker=str(data.get("ticker", "")),
            direction=str(data.get("direction", "LONG")),
            conviction=int(data.get("conviction", 5)),
            target=float(data.get("target", 0.0)),
            stop=float(data.get("stop", 0.0)),
            catalyst=str(data.get("catalyst", "")),
            catalyst_date=data.get("catalyst_date"),
            summary=str(data.get("summary", "")),
            session_id=str(data.get("session_id", "")),
        )


class MemoryDocument:
    """In-memory representation of MEMORY.md."""

    def __init__(
        self,
        active_theses: list[ThesisEntry] | None = None,
        watchpoints: list[str] | None = None,
        preferences: dict[str, str] | None = None,
        updated_at: datetime | None = None,
    ) -> None:
        self.active_theses: list[ThesisEntry] = active_theses or []
        self.watchpoints: list[str] = watchpoints or []
        self.preferences: dict[str, str] = preferences or {}
        self.updated_at: datetime = updated_at or datetime.now()

    def is_empty(self) -> bool:
        return not self.active_theses and not self.watchpoints and not self.preferences


# ======================================================================
# Parsing
# ======================================================================


def _parse_memory(text: str) -> MemoryDocument:
    """Parse MEMORY.md text into a MemoryDocument."""
    # Split frontmatter from body
    frontmatter: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            frontmatter = _parse_frontmatter(parts[1])
            body = parts[2]

    updated_at = None
    raw_updated = frontmatter.get("updated_at", "").strip('"')
    if raw_updated:
        try:
            updated_at = datetime.fromisoformat(raw_updated)
        except (ValueError, TypeError):
            pass

    # Parse sections from body
    watchpoints = _parse_list_section(body, "Watchpoints")
    preferences = _parse_preferences_section(body)

    return MemoryDocument(
        active_theses=[],  # theses are always rebuilt from FactStore on refresh
        watchpoints=watchpoints,
        preferences=preferences,
        updated_at=updated_at or datetime.now(),
    )


def _parse_frontmatter(text: str) -> dict[str, str]:
    """Parse simple YAML-like key: value frontmatter (no nested structures)."""
    result: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            result[key.strip()] = value.strip()
    return result


def _parse_list_section(body: str, section_name: str) -> list[str]:
    """Parse a markdown list section into strings."""
    items: list[str] = []
    in_section = False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## ") and section_name in stripped:
            in_section = True
            continue
        if stripped.startswith("## ") and in_section:
            break
        if not in_section:
            continue
        if stripped.startswith("- "):
            items.append(stripped[2:].strip())
    return items


def _parse_preferences_section(body: str) -> dict[str, str]:
    """Parse the Preferences section into key-value pairs."""
    prefs: dict[str, str] = {}
    in_section = False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## ") and "Preferences" in stripped:
            in_section = True
            continue
        if stripped.startswith("## ") and in_section:
            break
        if not in_section:
            continue
        if stripped.startswith("- ") and ":" in stripped:
            key, _, value = stripped[2:].partition(":")
            prefs[key.strip()] = value.strip()
    return prefs


# ======================================================================
# Rendering
# ======================================================================


def _render_memory(doc: MemoryDocument) -> str:
    """Render a MemoryDocument as MEMORY.md text."""
    lines: list[str] = []

    # Frontmatter
    lines.append("---")
    lines.append(f"version: {_MEMORY_VERSION}")
    lines.append(f"updated_at: \"{doc.updated_at.isoformat()}\"")
    lines.append("---")
    lines.append("")
    lines.append("# Long-Term Memory")
    lines.append("")

    # Active Theses
    lines.append("## Active Theses")
    lines.append("")
    if doc.active_theses:
        for t in doc.active_theses:
            catalyst_part = f", catalyst: {t.catalyst}" if t.catalyst else ""
            when_part = f" ({t.catalyst_date})" if t.catalyst_date else ""
            lines.append(
                f"- **{t.ticker}** {t.direction} (conviction {t.conviction}/10) "
                f"— target ${t.target:,.2f} / stop ${t.stop:,.2f}"
                f"{catalyst_part}{when_part}"
            )
            if t.summary:
                lines.append(f"  - {t.summary}")
    else:
        lines.append("No active theses.")
    lines.append("")

    # Watchpoints
    lines.append("## Watchpoints")
    lines.append("")
    if doc.watchpoints:
        for wp in doc.watchpoints:
            lines.append(f"- {wp}")
    else:
        lines.append("No watchpoints set.")
    lines.append("")

    # Preferences
    lines.append("## Preferences")
    lines.append("")
    if doc.preferences:
        for key, value in doc.preferences.items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("No preferences set.")
    lines.append("")

    return "\n".join(lines)


def _render_bootstrap(doc: MemoryDocument) -> str:
    """Generate BOOTSTRAP.md from a MemoryDocument."""
    lines: list[str] = [_BOOTSTRAP_HEADER]

    if doc.active_theses:
        lines.append("## Current Positions & Theses")
        lines.append("")
        for t in doc.active_theses:
            catalyst_info = f" Catalyst: {t.catalyst}" if t.catalyst else ""
            when_info = f" ({t.catalyst_date})" if t.catalyst_date else ""
            lines.append(
                f"- {t.ticker}: {t.direction} conviction {t.conviction}/10, "
                f"target ${t.target:,.2f} / stop ${t.stop:,.2f}.{catalyst_info}{when_info}"
            )
        lines.append("")

    if doc.watchpoints:
        lines.append("## Watchpoints")
        lines.append("")
        for wp in doc.watchpoints:
            lines.append(f"- {wp}")
        lines.append("")

    if doc.preferences:
        lines.append("## User Preferences")
        lines.append("")
        for key, value in doc.preferences.items():
            lines.append(f"- {key}: {value}")
        lines.append("")

    return "\n".join(lines)


# ======================================================================
# FactStore integration
# ======================================================================


def _theses_from_fact_store(fact_store: "FactStore") -> list[ThesisEntry]:
    """Build ThesisEntry list from all open theses in the FactStore."""
    entries: list[ThesisEntry] = []
    for t in fact_store.get_open_theses():
        direction = "LONG" if t.target_price >= t.entry_zone_high else "SHORT"
        entries.append(
            ThesisEntry(
                ticker=t.ticker,
                direction=direction,
                conviction=t.conviction,
                target=t.target_price,
                stop=t.stop_loss,
                catalyst=t.catalyst,
                catalyst_date=t.catalyst_date,
                summary=t.summary,
                session_id=t.session_id,
            )
        )
    return entries


__all__ = ["LongTermMemory", "MemoryDocument", "ThesisEntry"]
