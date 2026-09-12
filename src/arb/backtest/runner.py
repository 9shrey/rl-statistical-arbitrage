"""Run a policy through the env and collect equity curve / positions / actions.

A policy declares whether it emits continuous actions via an ``is_continuous``
attribute. The runner picks the matching environment from that: coercing a
continuous action with ``int()`` would silently truncate it (0.7 -> 0), and a
target position of -1.0 would reach the discrete env's lookup table as ``-1`` and
raise ``KeyError``.
"""
from __future__ import annotations

import numpy as np

from arb.env.gym_env import EnvSpec, PairsTradingEnv, PairsTradingEnvContinuous
from arb.policy.base import Policy


def _is_continuous(policy: Policy) -> bool:
    return bool(getattr(policy, "is_continuous", False))


def _make_env(spec: EnvSpec, policy: Policy, seed: int):  # type: ignore[no-untyped-def]
    env_cls = PairsTradingEnvContinuous if _is_continuous(policy) else PairsTradingEnv
    return env_cls(spec, seed=seed)


def run_policy(spec: EnvSpec, policy: Policy, seed: int = 0) -> np.ndarray:
    """Return equity curve as a numpy array of length T+1 (initial 1.0 + T steps)."""
    equity, _positions, _actions = run_policy_full(spec, policy, seed=seed)
    return equity


def run_policy_full(
    spec: EnvSpec, policy: Policy, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (equity, positions, actions). All length-T+1 / T as appropriate.

    ``actions`` is integer-typed for discrete policies and float-typed for
    continuous ones.
    """
    continuous = _is_continuous(policy)
    env = _make_env(spec, policy, seed)
    obs, _ = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    equity = [env.portfolio.equity]
    positions = [env.portfolio.position]
    actions: list[float] = []
    while True:
        raw = policy.predict(obs, deterministic=True)
        action = float(raw) if continuous else int(raw)
        actions.append(action)
        obs, _r, terminated, truncated, info = env.step(action)
        equity.append(info["equity"])
        positions.append(info["position"])
        if terminated or truncated:
            break
    return (
        np.asarray(equity, dtype=float),
        np.asarray(positions, dtype=float),
        np.asarray(actions, dtype=float if continuous else int),
    )
