"""Seeded RL training must reproduce (BIAS_CHECKLIST item 8).

Item 8 claims "numpy, torch, SB3, env, splitter all seeded. CI asserts equity
curve hash is stable across two runs." The existing determinism test compares
aggregate metrics from `configs/smoke.yaml`, which runs `algo: zscore_baseline` —
a deterministic rule. It would pass with torch and SB3 seeding entirely broken,
because it never touches them. These tests exercise the RL path itself.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from arb.backtest.runner import run_policy_full
from arb.env import CostModel, make_env_spec
from arb.utils.seeding import seed_everything

pytestmark = [pytest.mark.integration, pytest.mark.rl]

FEATURES = ["zscore", "realized_vol", "bid_ask_proxy"]


@pytest.fixture(autouse=True)
def _require_rl_stack():
    pytest.importorskip("gymnasium")
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("torch")


def _spec(n: int = 150):
    rng = np.random.default_rng(0)
    s = np.cumsum(rng.normal(0, 0.1, n))
    price_a, price_b = 100 + s, 50 + 0.0 * s
    df = pd.DataFrame(
        {
            "ts": pd.bdate_range("2020-01-01", periods=n),
            "price_a": price_a,
            "price_b": price_b,
            "hedge_ratio": np.full(n, 1.0),
            "spread": price_a - price_b,
            "zscore": (s - s.mean()) / (s.std() + 1e-9),
            "realized_vol": np.full(n, 0.2),
            "bid_ask_proxy": np.full(n, 0.001),
        }
    )
    return make_env_spec(df, FEATURES, CostModel())


def _equity_hash(equity: np.ndarray) -> str:
    """Round before hashing so trivial float noise is not mistaken for divergence."""
    return hashlib.sha256(np.asarray(equity).round(10).tobytes()).hexdigest()[:16]


def _train_and_run(algo: str, spec, seed: int) -> str:
    seed_everything(seed)
    if algo == "ppo":
        from arb.policy.ppo import train_ppo

        policy = train_ppo(spec, total_timesteps=512, seed=seed, n_steps=128, batch_size=32)
    else:
        from arb.policy.sac import train_sac

        policy = train_sac(
            spec,
            total_timesteps=512,
            seed=seed,
            buffer_size=2_000,
            batch_size=32,
            learning_starts=64,
        )
    equity, _positions, _actions = run_policy_full(spec, policy, seed=seed)
    return _equity_hash(equity)


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_same_seed_reproduces_the_equity_curve(algo: str) -> None:
    spec = _spec()
    assert _train_and_run(algo, spec, 42) == _train_and_run(algo, spec, 42)


@pytest.mark.parametrize("algo", ["ppo", "sac"])
def test_different_seeds_diverge(algo: str) -> None:
    """Guards the vacuous pass: a constant hash would satisfy the test above."""
    spec = _spec()
    assert _train_and_run(algo, spec, 42) != _train_and_run(algo, spec, 1234)
