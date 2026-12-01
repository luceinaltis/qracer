"""Tests for LongTermMemory — MEMORY.md / BOOTSTRAP.md cross-session memory."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from qracer.memory.fact_store import FactStore
from qracer.memory.long_term_memory import (
    LongTermMemory,
    MemoryDocument,
    ThesisEntry,
    _render_bootstrap,
    _render_memory,
)
from qracer.models.base import TradeThesis


def _make_thesis(
    ticker: str = "AAPL",
    target_price: float = 200.0,
    stop_loss: float = 160.0,
    conviction: int = 8,
    catalyst: str = "Q2 earnings beat",
    catalyst_date: str | None = None,
) -> TradeThesis:
    return TradeThesis(
        ticker=ticker,
        entry_zone=(170.0, 175.0),
        target_price=target_price,
        stop_loss=stop_loss,
        risk_reward_ratio=(target_price - 172.5) / (172.5 - stop_loss),
        catalyst=catalyst,
        catalyst_date=catalyst_date,
        conviction=conviction,
        summary=f"Long {ticker} thesis",
    )


@pytest.fixture
def user_dir(tmp_path: Path) -> Path:
    return tmp_path / ".qracer"


@pytest.fixture
def ltm(user_dir: Path) -> LongTermMemory:
    return LongTermMemory(user_dir)


@pytest.fixture
def fact_store() -> Iterator[FactStore]:
    store = FactStore()  # in-memory
    yield store
    store.close()


# ---------------------------------------------------------------------------
# MemoryDocument
# ---------------------------------------------------------------------------


class TestMemoryDocument:
    def test_empty_document(self) -> None:
        doc = MemoryDocument()
        assert doc.is_empty()
        assert doc.active_theses == []
        assert doc.watchpoints == []
        assert doc.preferences == {}

    def test_non_empty_with_theses(self) -> None:
        doc = MemoryDocument(active_theses=[ThesisEntry(ticker="AAPL")])
        assert not doc.is_empty()

    def test_non_empty_with_watchpoints(self) -> None:
        doc = MemoryDocument(watchpoints=["TSLA: watching delivery numbers"])
        assert not doc.is_empty()

    def test_non_empty_with_preferences(self) -> None:
        doc = MemoryDocument(preferences={"risk_tolerance": "moderate"})
        assert not doc.is_empty()


# ---------------------------------------------------------------------------
# ThesisEntry
# ---------------------------------------------------------------------------


class TestThesisEntry:
    def test_to_dict_round_trip(self) -> None:
        entry = ThesisEntry(
            ticker="AAPL",
            direction="LONG",
            conviction=8,
            target=200.0,
            stop=160.0,
            catalyst="Q2 earnings",
            catalyst_date="2026-07-01",
            summary="Long AAPL thesis",
            session_id="sess_001",
        )
        d = entry.to_dict()
        restored = ThesisEntry.from_dict(d)
        assert restored.ticker == "AAPL"
        assert restored.direction == "LONG"
        assert restored.conviction == 8
        assert restored.target == 200.0
        assert restored.stop == 160.0
        assert restored.catalyst == "Q2 earnings"
        assert restored.catalyst_date == "2026-07-01"
        assert restored.summary == "Long AAPL thesis"
        assert restored.session_id == "sess_001"

    def test_from_dict_defaults(self) -> None:
        entry = ThesisEntry.from_dict({})
        assert entry.ticker == ""
        assert entry.direction == "LONG"
        assert entry.conviction == 5
        assert entry.target == 0.0

    def test_to_dict_omits_empty_fields(self) -> None:
        entry = ThesisEntry(ticker="AAPL")
        d = entry.to_dict()
        assert "catalyst" not in d
        assert "catalyst_date" not in d
        assert "summary" not in d
        assert "session_id" not in d


# ---------------------------------------------------------------------------
# Rendering / Parsing round-trip
# ---------------------------------------------------------------------------


class TestRenderParse:
    def test_render_with_theses(self) -> None:
        doc = MemoryDocument(
            active_theses=[
                ThesisEntry(
                    ticker="AAPL",
                    direction="LONG",
                    conviction=8,
                    target=200.0,
                    stop=160.0,
                    catalyst="Q2 earnings",
                ),
                ThesisEntry(
                    ticker="TSLA",
                    direction="SHORT",
                    conviction=6,
                    target=150.0,
                    stop=250.0,
                ),
            ],
            watchpoints=["Semiconductors: AI demand monitoring"],
            preferences={"risk_tolerance": "moderate", "sectors": "Tech, Healthcare"},
            updated_at=datetime(2026, 12, 1, 12, 0, 0),
        )
        text = _render_memory(doc)
        assert "## Active Theses" in text
        assert "**AAPL**" in text
        assert "**TSLA**" in text
        assert "## Watchpoints" in text
        assert "Semiconductors" in text
        assert "## Preferences" in text
        assert "risk_tolerance" in text

    def test_render_empty_document(self) -> None:
        doc = MemoryDocument()
        text = _render_memory(doc)
        assert "No active theses" in text
        assert "No watchpoints set" in text
        assert "No preferences set" in text

    def test_save_load_preserves_watchpoints_and_prefs(self, ltm: LongTermMemory) -> None:
        """Saving and loading round-trips watchpoints and preferences."""
        doc = MemoryDocument(
            watchpoints=["TSLA: delivery numbers", "Semiconductors: AI demand"],
            preferences={"risk_tolerance": "moderate", "sectors": "Tech, Healthcare"},
            updated_at=datetime(2026, 12, 1, 12, 0, 0),
        )
        ltm.save(doc)
        loaded = ltm.load()
        assert loaded.watchpoints == ["TSLA: delivery numbers", "Semiconductors: AI demand"]
        assert loaded.preferences["risk_tolerance"] == "moderate"
        assert loaded.preferences["sectors"] == "Tech, Healthcare"
        assert loaded.updated_at == datetime(2026, 12, 1, 12, 0, 0)


# ---------------------------------------------------------------------------
# Bootstrap rendering
# ---------------------------------------------------------------------------


class TestBootstrap:
    def test_bootstrap_includes_theses(self) -> None:
        doc = MemoryDocument(
            active_theses=[
                ThesisEntry(
                    ticker="AAPL",
                    direction="LONG",
                    conviction=8,
                    target=200.0,
                    stop=160.0,
                    catalyst="Q2 earnings",
                )
            ],
        )
        text = _render_bootstrap(doc)
        assert "AAPL" in text
        assert "LONG" in text
        assert "conviction 8/10" in text

    def test_bootstrap_includes_watchpoints(self) -> None:
        doc = MemoryDocument(watchpoints=["TSLA: delivery numbers"])
        text = _render_bootstrap(doc)
        assert "TSLA: delivery numbers" in text

    def test_bootstrap_includes_preferences(self) -> None:
        doc = MemoryDocument(preferences={"risk_tolerance": "moderate"})
        text = _render_bootstrap(doc)
        assert "risk_tolerance" in text

    def test_bootstrap_empty_document(self) -> None:
        doc = MemoryDocument()
        text = _render_bootstrap(doc)
        assert "Session Context" in text
        # No sections should appear for empty doc
        assert "Current Positions" not in text
        assert "Watchpoints" not in text
        assert "User Preferences" not in text


# ---------------------------------------------------------------------------
# LongTermMemory file I/O
# ---------------------------------------------------------------------------


class TestLongTermMemoryIO:
    def test_load_nonexistent_returns_empty(self, ltm: LongTermMemory) -> None:
        doc = ltm.load()
        assert doc.is_empty()

    def test_save_and_load(self, ltm: LongTermMemory) -> None:
        doc = MemoryDocument(
            active_theses=[ThesisEntry(ticker="AAPL", conviction=8, target=200.0, stop=160.0)],
            watchpoints=["TSLA: delivery numbers"],
            preferences={"risk_tolerance": "moderate"},
        )
        ltm.save(doc)
        assert ltm.memory_path.exists()

        loaded = ltm.load()
        # Theses are always rebuilt from FactStore via refresh(), not from file
        assert loaded.active_theses == []
        # Watchpoints and preferences round-trip
        assert loaded.watchpoints == ["TSLA: delivery numbers"]
        assert loaded.preferences["risk_tolerance"] == "moderate"

    def test_load_bootstrap_nonexistent(self, ltm: LongTermMemory) -> None:
        assert ltm.load_bootstrap() is None

    def test_load_bootstrap_after_refresh(
        self, ltm: LongTermMemory, fact_store: FactStore
    ) -> None:
        fact_store.save_thesis(_make_thesis("AAPL"), session_id="s1")
        ltm.refresh(fact_store)

        bootstrap = ltm.load_bootstrap()
        assert bootstrap is not None
        assert "AAPL" in bootstrap

    def test_show_empty(self, ltm: LongTermMemory) -> None:
        text = ltm.show()
        assert "empty" in text.lower()

    def test_show_with_data(self, ltm: LongTermMemory) -> None:
        doc = MemoryDocument(
            watchpoints=["AAPL: earnings watch"],
            preferences={"risk_tolerance": "moderate"},
        )
        ltm.save(doc)
        text = ltm.show()
        assert "AAPL" in text


# ---------------------------------------------------------------------------
# FactStore integration
# ---------------------------------------------------------------------------


class TestFactStoreIntegration:
    def test_refresh_syncs_theses(
        self, ltm: LongTermMemory, fact_store: FactStore
    ) -> None:
        fact_store.save_thesis(_make_thesis("AAPL"), session_id="s1")
        fact_store.save_thesis(_make_thesis("MSFT", target_price=400.0), session_id="s1")

        doc = ltm.refresh(fact_store)
        tickers = {t.ticker for t in doc.active_theses}
        assert tickers == {"AAPL", "MSFT"}
        assert ltm.memory_path.exists()
        assert ltm.bootstrap_path.exists()

    def test_refresh_preserves_watchpoints(
        self, ltm: LongTermMemory, fact_store: FactStore
    ) -> None:
        # Set up initial memory with watchpoints
        doc = MemoryDocument(watchpoints=["TSLA: delivery numbers"])
        ltm.save(doc)

        # Refresh should preserve watchpoints
        fact_store.save_thesis(_make_thesis("AAPL"), session_id="s1")
        refreshed = ltm.refresh(fact_store)
        assert refreshed.watchpoints == ["TSLA: delivery numbers"]
        assert len(refreshed.active_theses) == 1

    def test_refresh_preserves_preferences(
        self, ltm: LongTermMemory, fact_store: FactStore
    ) -> None:
        doc = MemoryDocument(preferences={"risk_tolerance": "moderate"})
        ltm.save(doc)

        fact_store.save_thesis(_make_thesis("AAPL"), session_id="s1")
        refreshed = ltm.refresh(fact_store)
        assert refreshed.preferences["risk_tolerance"] == "moderate"

    def test_refresh_with_superseded_thesis(
        self, ltm: LongTermMemory, fact_store: FactStore
    ) -> None:
        """Only open theses appear in memory."""
        fact_store.save_thesis(_make_thesis("AAPL", conviction=5), session_id="s1")
        fact_store.save_thesis(_make_thesis("AAPL", conviction=9), session_id="s2")

        doc = ltm.refresh(fact_store)
        assert len(doc.active_theses) == 1
        assert doc.active_theses[0].conviction == 9

    def test_refresh_empty_fact_store(
        self, ltm: LongTermMemory, fact_store: FactStore
    ) -> None:
        doc = ltm.refresh(fact_store)
        assert doc.active_theses == []

    def test_thesis_direction_detection(
        self, ltm: LongTermMemory, fact_store: FactStore
    ) -> None:
        """SHORT when target < entry_zone_high."""
        short_thesis = TradeThesis(
            ticker="TSLA",
            entry_zone=(250.0, 260.0),
            target_price=200.0,
            stop_loss=280.0,
            risk_reward_ratio=3.0,
            catalyst="Competition",
            catalyst_date=None,
            conviction=7,
            summary="Short TSLA",
        )
        fact_store.save_thesis(short_thesis, session_id="s1")

        doc = ltm.refresh(fact_store)
        assert doc.active_theses[0].direction == "SHORT"
