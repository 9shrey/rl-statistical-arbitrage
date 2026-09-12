"""Top-level CLI: ``arb ...`` (Typer)."""
from __future__ import annotations

import json
from pathlib import Path

import typer

from arb.config import load_config
from arb.utils.logging import get_logger

app = typer.Typer(add_completion=False, no_args_is_help=True, help="RL Statistical Arbitrage CLI.")
log = get_logger("arb.cli")


def _run_params(cfg, config_path: str) -> dict:  # type: ignore[no-untyped-def]
    """The parameters that have to match for a run to be reproducible."""
    params = {
        "config": str(config_path),
        "seed": cfg.seed,
        "algo": cfg.train.algo,
        "symbols": list(cfg.data.symbols),
        "start": str(cfg.data.start),
        "end": str(cfg.data.end),
        "hedge_window_days": cfg.spread.hedge_window_days,
        "zscore_window_days": cfg.spread.zscore_window_days,
        "regime_n_states": cfg.regime.n_states,
        "train_window_days": cfg.backtest.train_window_days,
        "test_window_days": cfg.backtest.test_window_days,
        "step_days": cfg.backtest.step_days,
        "commission_bps_per_side": cfg.costs.commission_bps_per_side,
        "slippage_half_spread_bps": cfg.costs.slippage_half_spread_bps,
        "impact_bps_per_pct_adv": cfg.costs.impact_bps_per_pct_adv,
    }
    # Only the hyperparameters of the algorithm actually in use.
    if cfg.train.algo in {"ppo", "sac"}:
        params["total_timesteps"] = cfg.train.total_timesteps
        hp = cfg.train.ppo if cfg.train.algo == "ppo" else cfg.train.sac
        params.update({f"{cfg.train.algo}_{k}": v for k, v in hp.model_dump().items()})
    return params


def _apply_point_in_time_universe(bars: dict, cfg, tracker) -> dict:  # type: ignore[no-untyped-def]
    """Drop bars outside each symbol's tradeable window.

    Vendor files routinely carry rows past a delisting. Left in, they let a
    backtest trade a name that no longer existed — textbook survivorship bias.
    """
    from arb.data.universe import clip_to_listing_window, load_universe

    snapshot = load_universe(cfg.data.universe_path)
    clipped: dict = {}
    dropped_total = 0
    for sym, df in bars.items():
        kept = clip_to_listing_window(df, sym, snapshot)
        dropped = len(df) - len(kept)
        if dropped:
            listing = snapshot.listing_for(sym)
            log.info(
                "PIT universe | %s | dropped %d bars outside listing window (%s..%s)",
                sym,
                dropped,
                listing.start.date(),
                listing.end.date() if listing.end else "open",
            )
        dropped_total += dropped
        clipped[sym] = kept
    tracker.log_metrics({"pit_bars_dropped": float(dropped_total)})
    return clipped


def _pipeline(config_path: str) -> dict:
    """End-to-end: load -> data -> features -> walk-forward -> metrics dict."""
    from arb.backtest.engine import aggregate, run_walk_forward
    from arb.data.ingest import align_pair, load_pair
    from arb.signals.features import build_features
    from arb.tracking import start_tracking
    from arb.utils.seeding import seed_everything

    cfg = load_config(config_path)
    seed_everything(cfg.seed)

    with start_tracking(cfg.mlflow, run_name=f"{cfg.train.algo}-{Path(config_path).stem}") as tracker:
        tracker.log_params(_run_params(cfg, config_path))

        bars = load_pair(
            source=cfg.data.source,
            cache_dir=cfg.data.cache_dir,
            symbols=cfg.data.symbols,
            start=str(cfg.data.start),
            end=str(cfg.data.end),
            seed=cfg.seed,
        )
        if cfg.data.universe_path:
            bars = _apply_point_in_time_universe(bars, cfg, tracker)
        pair = align_pair(bars)
        feats = build_features(pair, cfg.spread.hedge_window_days, cfg.spread.zscore_window_days)
        results = run_walk_forward(feats, cfg)
        agg = aggregate(results)

        tracker.log_metrics({**agg, "n_folds": len(results), "n_bars": len(feats)})
        # Per-fold metrics as a step series, so folds are comparable across runs.
        for r in results:
            tracker.log_metrics({f"fold_{k}": v for k, v in r.metrics.items()})

        out = {
            "config": str(config_path),
            "pair": [cfg.data.symbols[0], cfg.data.symbols[1]],
            "n_bars": len(feats),
            "n_folds": len(results),
            "aggregate": agg,
            "per_fold": [
                {"fold_id": r.fold_id, "metrics": r.metrics} for r in results
            ],
        }

        # Written inside the tracking context so the artifact lands on the run.
        art_dir = Path(cfg.artifacts_dir)
        art_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = art_dir / "smoke_metrics.json"
        metrics_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        tracker.log_artifact(metrics_path)

        return out


@app.command()
def smoke(config: str = typer.Option("configs/smoke.yaml", "--config", "-c")) -> None:
    """Run end-to-end smoke pipeline (data -> features -> walk-forward backtest)."""
    out = _pipeline(config)
    log.info(
        "smoke ok | folds=%d | mean_sharpe=%.3f | mean_total_return=%.3f",
        out["n_folds"],
        out["aggregate"].get("mean_sharpe", 0.0),
        out["aggregate"].get("mean_total_return", 0.0),
    )
    typer.echo(json.dumps(out["aggregate"], indent=2))


@app.command()
def train(config: str = typer.Option("configs/default.yaml", "--config", "-c")) -> None:
    """Train policy and run backtest end-to-end (alias of smoke for v1)."""
    smoke(config=config)


@app.command()
def backtest(config: str = typer.Option("configs/default.yaml", "--config", "-c")) -> None:
    """Run walk-forward backtest with the configured policy."""
    smoke(config=config)


@app.command()
def report(
    config: str = typer.Option("configs/default.yaml", "--config", "-c"),
    include_rl: bool = typer.Option(
        False,
        "--include-rl/--baselines-only",
        help="Also train and score PPO and SAC. Slow — they train once per fold.",
    ),
) -> None:
    """Generate a leaderboard comparing baselines vs configured policy."""
    from arb.backtest.engine import run_walk_forward
    from arb.config.schema import AppConfig
    from arb.data.ingest import align_pair, load_pair
    from arb.report.leaderboard import write_leaderboard
    from arb.signals.features import build_features
    from arb.utils.seeding import seed_everything

    cfg = load_config(config)
    seed_everything(cfg.seed)
    bars = load_pair(
        source=cfg.data.source,
        cache_dir=cfg.data.cache_dir,
        symbols=cfg.data.symbols,
        start=str(cfg.data.start),
        end=str(cfg.data.end),
        seed=cfg.seed,
    )
    pair = align_pair(bars)
    feats = build_features(pair, cfg.spread.hedge_window_days, cfg.spread.zscore_window_days)
    algos = ["zscore_baseline", "grid_baseline", "buy_hold"]
    if include_rl:
        # Both are trained per fold, so this multiplies runtime by the number of folds.
        algos += ["ppo", "sac"]

    out: dict = {}
    for algo in algos:
        log.info("leaderboard | running %s", algo)
        cfg_local = AppConfig(**{**cfg.model_dump(), "train": {**cfg.train.model_dump(), "algo": algo}})
        out[algo] = run_walk_forward(feats, cfg_local)
    art_dir = Path(cfg.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    p = write_leaderboard(out, art_dir / "leaderboard.md")
    typer.echo(f"Leaderboard written to {p}")


if __name__ == "__main__":  # pragma: no cover
    app()
