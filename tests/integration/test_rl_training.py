"""End-to-end RL training smoke tests.

These exist because ``train_ppo`` was broken for the entire life of the repo and
nothing caught it: no test had ever invoked it. Budgets are deliberately tiny —
the assertion is "training runs and yields a usable policy", not "the policy is
any good".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arb.env import CostModel, PairsTradingEnv, make_env_spec

pytestmark = [pytest.mark.integration, pytest.mark.rl]

FEATURES = ["zscore", "realized_vol", "bid_ask_proxy"]


def _spec(n: int = 120):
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


@pytest.fixture(autouse=True)
def _require_rl_stack():
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("torch")


def test_train_ppo_runs_and_returns_a_usable_policy() -> None:
    from arb.policy.ppo import train_ppo

    adapter = train_ppo(_spec(), total_timesteps=128, seed=0, n_steps=64, batch_size=32)
    action = adapter.predict(np.zeros(len(FEATURES) + 1, dtype=np.float32))
    assert action in {0, 1, 2}


def test_train_sac_runs_and_returns_a_usable_policy() -> None:
    from arb.policy.sac import train_sac

    adapter = train_sac(
        _spec(),
        total_timesteps=128,
        seed=0,
        buffer_size=1_000,
        batch_size=32,
        learning_starts=32,
    )
    action = adapter.predict(np.zeros(len(FEATURES) + 1, dtype=np.float32))
    assert isinstance(action, float)
    assert -1.0 <= action <= 1.0


def test_sac_rejects_the_discrete_env() -> None:
    """Why ``PairsTradingEnvContinuous`` has to exist at all.

    SAC is continuous-control only. Pointing it at the ternary env raises, so the
    two algorithms genuinely need two environments — this is not indirection for
    its own sake.
    """
    from stable_baselines3 import SAC
    from stable_baselines3.common.vec_env import DummyVecEnv

    spec = _spec()
    venv = DummyVecEnv([lambda: PairsTradingEnv(spec, seed=0)])
    with pytest.raises(AssertionError, match="Box"):
        SAC("MlpPolicy", venv, device="cpu", verbose=0)


def test_trained_policies_drive_the_env_to_termination() -> None:
    """A policy that trains but cannot be stepped through an episode is still broken."""
    from arb.env import PairsTradingEnvContinuous
    from arb.policy.sac import train_sac

    spec = _spec(80)
    adapter = train_sac(
        spec,
        total_timesteps=128,
        seed=0,
        buffer_size=1_000,
        batch_size=32,
        learning_starts=32,
    )
    env = PairsTradingEnvContinuous(spec, seed=0)
    obs, _ = env.reset(seed=0)
    done = False
    steps = 0
    while not done:
        _, _r, term, trunc, _ = env.step(adapter.predict(obs))
        done = term or trunc
        steps += 1
        assert steps <= 200, "episode failed to terminate"
    assert steps > 0
