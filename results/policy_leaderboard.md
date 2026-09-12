# Policy Leaderboard — trained agents vs baselines

Reproduce with:

```bash
arb report -c configs/leaderboard.yaml --include-rl
```

All five policies run on **identical walk-forward folds, identical cost model, identical seed (42)**.
PPO and SAC are trained fresh on each fold's training window and evaluated on that fold's test window;
no fold's test data is seen during its own training.

| policy | folds | mean_total_return | mean_sharpe | mean_sortino | mean_calmar | mean_max_drawdown | mean_hit_rate | mean_turnover |
|---|---|---|---|---|---|---|---|---|
| zscore_baseline | 9 | -0.0944 | -1.0093 | -0.9572 | 2.2044 | 0.2089 | 0.2685 | 0.1833 |
| grid_baseline | 9 | -0.0854 | -0.8421 | -1.0471 | 0.6877 | 0.2145 | 0.3259 | 0.1796 |
| buy_hold | 9 | -0.0157 | -0.0024 | 0.2218 | 0.8344 | 0.2159 | 0.4852 | 0.0167 |
| **ppo** | 9 | **0.0159** | **0.3598** | 0.8822 | 6.4606 | 0.1297 | 0.3111 | 0.0352 |
| sac | 9 | -0.0180 | -0.5131 | 0.0529 | 1.5052 | **0.0360** | 0.4704 | 0.0165 |

## What this shows

- **PPO is the only policy with a positive mean return and Sharpe** on this data. It also turns over
  far less than either z-score baseline (0.035 vs ~0.18), so the result is not an artifact of trading
  more.
- **SAC does not beat PPO here.** It produces by far the smallest drawdown (3.6% vs 13–21%) and the
  second-highest hit rate, but negative Sharpe — it sizes down and holds, which limits losses without
  generating return. That is a plausible outcome for continuous position sizing trained on a small
  budget, not evidence that continuous control is wrong for the problem.
- **Both z-score baselines lose money** and lose it with high turnover, which is the usual failure mode
  of a fixed-threshold mean-reversion rule on a spread that is not reliably mean-reverting.

## What this does NOT show

- These are **modest training budgets** (3,000 timesteps per fold, see `configs/leaderboard.yaml`) on a
  **synthetic fixture pair**. Nothing here transfers to live markets.
- Nine folds is a small sample. The ranking between PPO and SAC is well within what a different seed
  could reverse — see `tests/integration/test_rl_determinism.py`, which asserts that different seeds
  produce genuinely different equity curves.
- No hyperparameter search was run for either agent. The baselines' parameters were not tuned either,
  which keeps the comparison like-for-like but means none of the five is at its best.

The honest summary: on this fixture, with these budgets, PPO beat three baselines and SAC did not.
