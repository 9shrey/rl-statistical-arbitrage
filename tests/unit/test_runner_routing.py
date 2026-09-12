"""The backtest runner must pair a policy with the environment it was trained for.

Before ``is_continuous`` existed the runner always built the discrete env and cast
the action with ``int()``. A continuous policy would therefore have had its
positions silently truncated (0.7 -> 0), and a target position of -1.0 would have
reached ``_ACTION_TO_POS[-1]`` and raised ``KeyError``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arb.backtest.runner import run_policy_full
from arb.env import CostModel, make_env_spec

FEATURES = ["zscore", "realized_vol", "bid_ask_proxy"]


def _spec(n: int = 30):
    rng = np.random.default_rng(0)
    spread = np.cumsum(rng.normal(0, 0.1, n))
    price_a = 100 + spread
    price_b = 50 + 0.0 * spread
    df = pd.DataFrame(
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
    return make_env_spec(df, FEATURES, CostModel())


class _ConstantContinuousPolicy:
    is_continuous = True

    def __init__(self, value: float):
        self._value = value

    def reset(self) -> None:
        return None

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> float:
        return self._value


class _ConstantDiscretePolicy:
    is_continuous = False

    def __init__(self, action: int):
        self._action = action

    def reset(self) -> None:
        return None

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> int:
        return self._action


@pytest.mark.parametrize("value", [0.4, -0.75, 0.05])
def test_continuous_positions_survive_the_runner_intact(value: float) -> None:
    """The exact fractional position must reach the portfolio, not a truncation."""
    _equity, positions, actions = run_policy_full(_spec(), _ConstantContinuousPolicy(value))
    assert actions.dtype.kind == "f"
    assert positions[1:] == pytest.approx(value)


def test_continuous_policy_at_full_short_does_not_raise() -> None:
    """-1.0 would have hit the discrete lookup table as the key -1."""
    _equity, positions, _actions = run_policy_full(_spec(), _ConstantContinuousPolicy(-1.0))
    assert positions[1:] == pytest.approx(-1.0)


def test_discrete_policy_still_routes_to_the_discrete_env() -> None:
    from arb.env import ACTION_LONG

    _equity, positions, actions = run_policy_full(_spec(), _ConstantDiscretePolicy(ACTION_LONG))
    assert actions.dtype.kind == "i"
    assert positions[1:] == pytest.approx(1.0)


def test_policy_without_the_flag_defaults_to_discrete() -> None:
    """Baseline policies predate the flag and must keep working unchanged."""

    class _Legacy:
        def predict(self, obs: np.ndarray, deterministic: bool = True) -> int:
            return 0

    _equity, _positions, actions = run_policy_full(_spec(), _Legacy())
    assert actions.dtype.kind == "i"
