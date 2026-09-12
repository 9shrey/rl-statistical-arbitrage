"""Continuous-action environment.

Also guards the regression that made the whole RL path unusable: ``PairsTradingEnv``
did not subclass ``gymnasium.Env``, so Stable-Baselines3 rejected it before any
algorithm was constructed and ``train_ppo`` raised on every invocation. Nothing in
the suite exercised the RL path, so it went unnoticed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arb.env import (
    CostModel,
    PairsTradingEnv,
    PairsTradingEnvContinuous,
    make_env_spec,
)

FEATURES = ["zscore", "realized_vol", "bid_ask_proxy"]


def _toy_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    spread = np.cumsum(rng.normal(0, 0.1, n))
    price_a = 100 + spread
    price_b = 50 + 0.0 * spread
    return pd.DataFrame(
        {
            "ts": pd.bdate_range("2020-01-01", periods=n),
            "price_a": price_a,
            "price_b": price_b,
            "hedge_ratio": np.full(n, 1.0),
            "spread": price_a - 1.0 * price_b,
            "zscore": (spread - spread.mean()) / (spread.std() + 1e-9),
            "realized_vol": np.full(n, 0.2),
            "bid_ask_proxy": np.full(n, 0.001),
        }
    )


def _spec(n: int = 60):
    return make_env_spec(_toy_df(n), FEATURES, CostModel())


# --- the F11 regression guards -------------------------------------------------


def test_discrete_env_is_a_real_gymnasium_env() -> None:
    """SB3 checks ``isinstance(env, gymnasium.Env)``; attributes alone are not enough."""
    gym = pytest.importorskip("gymnasium")
    assert isinstance(PairsTradingEnv(_spec(), seed=0), gym.Env)


def test_continuous_env_is_a_real_gymnasium_env() -> None:
    gym = pytest.importorskip("gymnasium")
    assert isinstance(PairsTradingEnvContinuous(_spec(), seed=0), gym.Env)


def test_action_spaces_differ_as_the_algorithms_require() -> None:
    spaces = pytest.importorskip("gymnasium.spaces")
    assert isinstance(PairsTradingEnv(_spec(), seed=0).action_space, spaces.Discrete)
    assert isinstance(PairsTradingEnvContinuous(_spec(), seed=0).action_space, spaces.Box)


# --- continuous action semantics -----------------------------------------------


@pytest.mark.parametrize(
    ("action", "expected"),
    [(0.0, 0.0), (1.0, 1.0), (-1.0, -1.0), (0.35, 0.35), (-0.6, -0.6)],
)
def test_action_maps_to_target_position(action: float, expected: float) -> None:
    env = PairsTradingEnvContinuous(_spec(), seed=0)
    env.reset(seed=0)
    env.step(np.array([action], dtype=np.float32))
    assert env.portfolio.position == pytest.approx(expected)


@pytest.mark.parametrize("action", [5.0, -5.0, 1.7, -3.2])
def test_out_of_bounds_actions_are_clipped(action: float) -> None:
    """A Gaussian policy can propose values outside the declared bounds."""
    env = PairsTradingEnvContinuous(_spec(), seed=0)
    env.reset(seed=0)
    env.step(np.array([action], dtype=np.float32))
    assert -1.0 <= env.portfolio.position <= 1.0
    assert env.portfolio.position == pytest.approx(np.clip(action, -1.0, 1.0))


def test_fractional_sizing_costs_proportionally_less_than_a_full_flip() -> None:
    """Partial sizing must be priced on ``abs(delta_position)``, not charged flat.

    Without this the continuous env would be strictly worse than the discrete one:
    the agent could scale in for free.
    """
    small = PairsTradingEnvContinuous(_spec(), seed=0)
    small.reset(seed=0)
    _, _, _, _, info_small = small.step(np.array([0.25], dtype=np.float32))

    full = PairsTradingEnvContinuous(_spec(), seed=0)
    full.reset(seed=0)
    _, _, _, _, info_full = full.step(np.array([1.0], dtype=np.float32))

    # Same per-unit cost rate, but the smaller trade moves equity far less.
    assert info_small["cost_bps"] == pytest.approx(info_full["cost_bps"])
    small_drop = 1.0 - info_small["equity"]
    full_drop = 1.0 - info_full["equity"]
    assert small_drop < full_drop
    assert small_drop == pytest.approx(full_drop * 0.25, rel=1e-6)


def test_holding_a_position_incurs_no_new_trading_cost() -> None:
    env = PairsTradingEnvContinuous(_spec(), seed=0)
    env.reset(seed=0)
    env.step(np.array([0.5], dtype=np.float32))
    _, _, _, _, info = env.step(np.array([0.5], dtype=np.float32))
    assert info["cost_bps"] == pytest.approx(0.0)


def test_continuous_env_runs_to_termination() -> None:
    env = PairsTradingEnvContinuous(_spec(40), seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape[0] == len(FEATURES) + 1
    rng = np.random.default_rng(0)
    done = False
    steps = 0
    while not done:
        action = rng.uniform(-1.0, 1.0, size=(1,)).astype(np.float32)
        _, _reward, term, trunc, _ = env.step(action)
        done = term or trunc
        steps += 1
        assert steps <= 100, "episode failed to terminate"
    assert steps > 0
