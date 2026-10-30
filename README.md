# RL Statistical Arbitrage Engine

[![ci](https://github.com/9shrey/rl-statistical-arbitrage/actions/workflows/ci.yml/badge.svg)](https://github.com/9shrey/rl-statistical-arbitrage/actions/workflows/ci.yml)

A walk-forward research framework for pairs trading with cointegration-based pair selection, trailing-only features, transaction-cost-adjusted backtests, baseline policies, and optional PPO and SAC agents.

This is a research/backtesting project, not a live trading system. It is built to make implementation claims inspectable in code and tests.

## What It Does

- Selects candidate pairs with Engle-Granger, Johansen, return correlation, sample-size, and half-life filters.
- Builds rolling hedge ratios and z-scores using trailing windows only.
- Runs walk-forward backtests with pair selection performed on each training window only.
- Models commission, half-spread slippage, and simple linear market impact.
- Compares buy-hold spread exposure, static z-score, grid-search z-score, PPO, and SAC when enabled.
- Generates a leaderboard with total return, annualized return/volatility, Sharpe, Sortino, Calmar, max drawdown, turnover, trades, transaction costs, and final equity.
- Supports fixture-backed point-in-time universe snapshots for tests and local experiments.
- Optionally logs configs, selected pairs, metrics, leaderboard artifacts, and equity hashes to MLflow.

## Architecture

```mermaid
flowchart LR
    Raw["Bars + optional universe snapshots"] --> Pairs["Pair selection<br/>Engle-Granger / Johansen"]
    Pairs --> Features["Feature engineering<br/>spread, z-score, microstructure"]
    Features --> Env["Trading environment<br/>costs + drawdown reward"]
    Env --> Agent["Policy layer<br/>baselines / PPO / SAC"]
    Agent --> Backtest["Walk-forward backtest"]
    Backtest --> MLflow["MLflow run metadata"]
    Backtest --> Results["artifacts/<br/>leaderboard + report JSON"]
```

| Layer | Implementation |
|---|---|
| Data | Fixture/CSV/yfinance loaders, aligned OHLCV bars |
| Universe | Optional effective-dated snapshot CSV via `arb.data.universe.universe_at` |
| Pair selection | `arb.signals.cointegration` Engle-Granger, Johansen, half-life scoring |
| Features | Rolling hedge ratio, spread, z-score, realized volatility, bid-ask proxy |
| Regime features | HMM/Gaussian mixture fit on train folds; online-style state prediction |
| Environment | Gymnasium pairs-trading envs: discrete (flat / long / short) and continuous (target position in [-1, +1]) |
| Policies | Buy-hold, static z-score, grid z-score, PPO, SAC |
| Reporting | Markdown leaderboard, JSON report, optional MLflow logging |

## Implemented vs Future Work

Implemented:

- Discrete action environment: flat, long spread, short spread.
- Continuous action environment: target position in [-1, +1], so size is a decision, not just side.
- PPO via Stable-Baselines3 on the discrete environment.
- SAC via Stable-Baselines3 on the continuous environment.
- Train-window-only cointegration pair selection.
- Point-in-time universe snapshots: an effective-dated listing table drops bars outside a symbol's
  tradeable window, set via `data.universe_path`.
- Transaction-cost-adjusted fold metrics and leaderboard reports.
- Local MLflow logging behind `mlflow.enabled: true` — params, per-fold and aggregate metrics, and
  run artifacts.

Future work:

- Real survivorship-bias control depends on high-quality historical index membership and delisting data. The repo includes a fixture-backed PIT mechanism, not a complete vendor-grade universe database.
- yfinance data is convenient for demos but not institutional research data.

## How To Run

```bash
python -m pip install -U pip
python -m pip install -e ".[dev,stats,rl,viz,data]"

make test
make smoke
make report CONFIG=configs/smoke.yaml
```

Leaderboard with trained PPO and SAC agents (fixture data, 9 folds; writes `results/policy_leaderboard.md`):

```bash
arb report --config configs/leaderboard.yaml --include-rl
```

Longer research-style run using downloaded daily bars (yfinance):

```bash
make report CONFIG=configs/fast.yaml
```

## Research Rigor

- Trailing-only rolling hedge ratios and z-scores.
- Walk-forward validation with expanding train windows and fixed test windows.
- Pair selection is repeated per fold using training prices only.
- Optional universe snapshots are resolved as of the fold training start.
- HMM/regime models are fit on train data only and not refit on test folds.
- Baselines are reported alongside PPO and SAC rather than hidden.
- Metrics are transaction-cost-adjusted.
- Tests cover no-look-ahead signals, pair-selection leakage boundaries, cost effects, config validation, regime no-refit behavior, deterministic smoke runs, and report contents.

## Limitations

- Not financial advice.
- No live trading, broker integration, order management, or production risk system.
- Fixture PIT snapshots prove the mechanism; they are not a complete historical equity universe.
- Backtests can still suffer from survivorship bias if the point-in-time universe inputs are replaced with naive ticker lists.
- RL policies are unstable across seeds and can overfit small walk-forward windows.
- yfinance bars may contain adjustments, missing data, and vendor quirks.
- PPO may fail to beat simple z-score baselines; the report states the result instead of assuming outperformance.
- The same applies to SAC: a continuous action space lets the agent size positions, which is not by
  itself evidence that it should. Compare against the baselines before believing it.
- PIT filtering is only as good as the snapshot it is given; with no `universe_path` configured, no
  survivorship control is applied at all.

## Useful Files

- `src/arb/signals/cointegration.py` - cointegration tests and pair selection
- `src/arb/backtest/engine.py` - walk-forward execution
- `src/arb/report/leaderboard.py` - leaderboard rendering
- `configs/smoke.yaml` - fast fixture run
- `configs/leaderboard.yaml` - baselines vs PPO vs SAC comparison
- `results/policy_leaderboard.md` - committed leaderboard from that run
- `docs/resume_bullets.md` - safe resume wording

Keywords: statistical arbitrage, pairs trading, cointegration, PPO, SAC, Gymnasium, HMM, walk-forward validation, transaction costs, Sharpe, Sortino, Calmar.
