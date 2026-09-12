"""The point-in-time universe must actually be wired into the pipeline.

The original `universe_at` was not merely a stub — it was never imported by
anything. A correct implementation that nothing calls controls no bias at all, so
this asserts the wiring, not just the function.
"""
from __future__ import annotations

import pandas as pd
import pytest
import yaml

from arb.cli import _pipeline

pytestmark = pytest.mark.integration

DELIST = pd.Timestamp("2021-06-30")


def _write_config(tmp_path, fixtures_dir, repo_root, *, universe: bool, name: str) -> str:
    work = tmp_path / name
    work.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((repo_root / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    cfg["data"]["symbols"] = ["SYNA", "SYNC"]
    cfg["data"]["cache_dir"] = str(fixtures_dir)
    if universe:
        cfg["data"]["universe_path"] = str(fixtures_dir / "universe.csv")
    cfg["artifacts_dir"] = str(work / "artifacts")
    p = work / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(p)


def test_delisted_symbol_bars_are_excluded_from_the_backtest(
    tmp_path, fixtures_dir, repo_root
) -> None:
    """SYNC delisted 2021-06-30; its stale bars must not reach the backtest."""
    without = _pipeline(
        _write_config(tmp_path, fixtures_dir, repo_root, universe=False, name="naive")
    )
    with_pit = _pipeline(
        _write_config(tmp_path, fixtures_dir, repo_root, universe=True, name="pit")
    )

    assert with_pit["n_bars"] < without["n_bars"], (
        "point-in-time filtering should remove the post-delisting bars"
    )


def test_pit_run_stops_at_the_delisting_date(tmp_path, fixtures_dir, repo_root) -> None:
    """Guards the failure mode where filtering 'works' but trims the wrong end."""
    from arb.data import align_pair, clip_to_listing_window, load_pair, load_universe

    snapshot = load_universe(fixtures_dir / "universe.csv")
    bars = load_pair(
        source="fixture",
        cache_dir=str(fixtures_dir),
        symbols=["SYNA", "SYNC"],
        start="2020-01-01",
        end="2022-12-31",
    )
    clipped = {s: clip_to_listing_window(df, s, snapshot) for s, df in bars.items()}
    pair = align_pair(clipped)

    assert pair["ts"].max() <= DELIST
    assert pair["ts"].min() >= pd.Timestamp("2020-01-01")
    assert len(pair) > 100, "should retain the pre-delisting history, not just a stub"


