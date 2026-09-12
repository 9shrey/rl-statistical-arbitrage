"""Point-in-time universe snapshots.

A backtest that asks "which symbols exist?" and gets today's answer has
survivorship bias baked in: it can only ever trade names that survived to the
present. This module answers the question as of a date instead.

A snapshot is an effective-dated listing table::

    symbol,start_date,end_date
    SYNA,2020-01-02,
    SYNC,2020-01-02,2021-06-30

An empty ``end_date`` means still listed. A symbol is tradeable on ``d`` when
``start_date <= d <= end_date``.

The previous implementation of this module was a pass-through that ignored its
date argument and returned every configured symbol, so no filtering happened and
nothing called it. It is deliberately not preserved: a PIT function that silently
declines to filter is worse than no PIT function, because the bias checklist
counts it as a control.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

UNIVERSE_COLS = ["symbol", "start_date", "end_date"]


@dataclass(frozen=True)
class Listing:
    """One symbol's tradeable window. ``end`` is ``None`` while still listed."""

    symbol: str
    start: pd.Timestamp
    end: pd.Timestamp | None

    def covers(self, date: pd.Timestamp) -> bool:
        if date < self.start:
            return False
        return self.end is None or date <= self.end


@dataclass(frozen=True)
class UniverseSnapshot:
    listings: tuple[Listing, ...]

    def symbols_at(self, date: str | pd.Timestamp) -> list[str]:
        """Symbols tradeable on ``date``, in snapshot order."""
        d = pd.Timestamp(date)
        return [listing.symbol for listing in self.listings if listing.covers(d)]

    def is_tradeable(self, symbol: str, date: str | pd.Timestamp) -> bool:
        d = pd.Timestamp(date)
        return any(listing.symbol == symbol and listing.covers(d) for listing in self.listings)

    def listing_for(self, symbol: str) -> Listing | None:
        for listing in self.listings:
            if listing.symbol == symbol:
                return listing
        return None

    def known_symbols(self) -> list[str]:
        return [listing.symbol for listing in self.listings]


def load_universe(path: str | Path) -> UniverseSnapshot:
    """Read an effective-dated listing table from CSV."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Universe snapshot not found: {p}")
    df = pd.read_csv(p)
    missing = [c for c in UNIVERSE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Universe snapshot {p} missing columns: {missing}")

    listings: list[Listing] = []
    for row in df.itertuples(index=False):
        end_raw = row.end_date
        end = None if pd.isna(end_raw) or str(end_raw).strip() == "" else pd.Timestamp(end_raw)
        start = pd.Timestamp(row.start_date)
        if end is not None and end < start:
            raise ValueError(
                f"Universe snapshot {p}: {row.symbol} has end_date {end.date()} "
                f"before start_date {start.date()}"
            )
        listings.append(Listing(symbol=str(row.symbol), start=start, end=end))
    return UniverseSnapshot(listings=tuple(listings))


def universe_at(
    date: str | pd.Timestamp,
    symbols: list[str],
    snapshot: UniverseSnapshot,
) -> list[str]:
    """Filter ``symbols`` down to those tradeable on ``date``.

    ``snapshot`` is required. A symbol absent from the snapshot is treated as not
    tradeable rather than silently allowed through — an unknown listing history is
    exactly the case survivorship bias hides in.
    """
    return [s for s in symbols if snapshot.is_tradeable(s, date)]


def clip_to_listing_window(
    bars: pd.DataFrame,
    symbol: str,
    snapshot: UniverseSnapshot,
) -> pd.DataFrame:
    """Drop bars outside ``symbol``'s tradeable window.

    Vendor files frequently carry rows past a delisting date (stale or
    back-adjusted). Those bars are not tradeable and must not reach a backtest.
    """
    listing = snapshot.listing_for(symbol)
    if listing is None:
        raise ValueError(f"{symbol} is not present in the universe snapshot")
    ts = pd.to_datetime(bars["ts"])
    mask = ts >= listing.start
    if listing.end is not None:
        mask &= ts <= listing.end
    return bars.loc[mask].reset_index(drop=True)
