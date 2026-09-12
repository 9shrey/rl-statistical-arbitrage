"""Point-in-time universe snapshots (BIAS_CHECKLIST item 2: survivorship bias).

The previous `universe_at` ignored its date argument and returned every symbol,
so the survivorship control the checklist claimed did not exist. These tests pin
the behaviour that replaced it.
"""
from __future__ import annotations

import pandas as pd
import pytest

from arb.data.universe import (
    UniverseSnapshot,
    clip_to_listing_window,
    load_universe,
    universe_at,
)

DELIST = pd.Timestamp("2021-06-30")


@pytest.fixture
def snapshot(fixtures_dir) -> UniverseSnapshot:
    return load_universe(fixtures_dir / "universe.csv")


def test_snapshot_loads_all_listings(snapshot: UniverseSnapshot) -> None:
    assert snapshot.known_symbols() == ["SYNA", "SYNB", "SYNC"]


def test_still_listed_symbols_have_no_end_date(snapshot: UniverseSnapshot) -> None:
    assert snapshot.listing_for("SYNA").end is None
    assert snapshot.listing_for("SYNC").end == DELIST


# --- the survivorship control itself -------------------------------------------


def test_delisted_symbol_is_present_before_its_delisting(snapshot: UniverseSnapshot) -> None:
    assert "SYNC" in snapshot.symbols_at("2021-01-15")


def test_delisted_symbol_disappears_after_its_delisting(snapshot: UniverseSnapshot) -> None:
    """The whole point: a backtest in 2022 must not be able to trade SYNC."""
    assert "SYNC" not in snapshot.symbols_at("2022-01-03")
    assert snapshot.symbols_at("2022-01-03") == ["SYNA", "SYNB"]


def test_delisting_date_itself_is_still_tradeable(snapshot: UniverseSnapshot) -> None:
    assert snapshot.is_tradeable("SYNC", DELIST)
    assert not snapshot.is_tradeable("SYNC", DELIST + pd.Timedelta(days=1))


def test_symbol_is_absent_before_it_listed() -> None:
    snap = load_universe_from_rows([("NEW", "2021-01-01", "")])
    assert not snap.is_tradeable("NEW", "2020-12-31")
    assert snap.is_tradeable("NEW", "2021-01-01")


def test_universe_at_filters_a_candidate_list(snapshot: UniverseSnapshot) -> None:
    candidates = ["SYNA", "SYNB", "SYNC"]
    assert universe_at("2021-01-15", candidates, snapshot) == ["SYNA", "SYNB", "SYNC"]
    assert universe_at("2022-01-03", candidates, snapshot) == ["SYNA", "SYNB"]


def test_unknown_symbol_is_not_silently_allowed_through(snapshot: UniverseSnapshot) -> None:
    """An unknown listing history is exactly where survivorship bias hides."""
    assert universe_at("2021-01-15", ["SYNA", "MYSTERY"], snapshot) == ["SYNA"]


# --- stale vendor bars ---------------------------------------------------------


def test_stale_bars_after_delisting_are_clipped(fixtures_dir, snapshot: UniverseSnapshot) -> None:
    """The SYNC fixture deliberately carries bars past its delisting, as vendor files do."""
    bars = pd.read_csv(fixtures_dir / "SYNC.csv", parse_dates=["ts"])
    assert (bars["ts"] > DELIST).sum() > 0, "fixture should contain stale bars to clip"

    clipped = clip_to_listing_window(bars, "SYNC", snapshot)
    assert len(clipped) < len(bars)
    assert clipped["ts"].max() <= DELIST


def test_clipping_leaves_a_still_listed_symbol_untouched(
    fixtures_dir, snapshot: UniverseSnapshot
) -> None:
    bars = pd.read_csv(fixtures_dir / "SYNA.csv", parse_dates=["ts"])
    assert len(clip_to_listing_window(bars, "SYNA", snapshot)) == len(bars)


def test_clipping_an_unknown_symbol_raises(fixtures_dir, snapshot: UniverseSnapshot) -> None:
    bars = pd.read_csv(fixtures_dir / "SYNA.csv", parse_dates=["ts"])
    with pytest.raises(ValueError, match="not present in the universe snapshot"):
        clip_to_listing_window(bars, "MYSTERY", snapshot)


# --- snapshot validation -------------------------------------------------------


def test_missing_snapshot_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_universe(tmp_path / "nope.csv")


def test_snapshot_missing_columns_raises(tmp_path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text("symbol,start_date\nAAA,2020-01-01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_universe(p)


def test_end_before_start_raises(tmp_path) -> None:
    p = tmp_path / "inverted.csv"
    p.write_text("symbol,start_date,end_date\nAAA,2021-01-01,2020-01-01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="before start_date"):
        load_universe(p)


# --- helper --------------------------------------------------------------------


def load_universe_from_rows(rows: list[tuple[str, str, str]]) -> UniverseSnapshot:
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        fh.write("symbol,start_date,end_date\n")
        for sym, start, end in rows:
            fh.write(f"{sym},{start},{end}\n")
        path = fh.name
    return load_universe(path)
