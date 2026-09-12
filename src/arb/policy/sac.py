"""SAC trainer wrapper around Stable-Baselines3 (optional dependency).

SAC is a continuous-control algorithm and rejects ``Discrete`` action spaces, so
it trains against :class:`~arb.env.gym_env.PairsTradingEnvContinuous` rather than
the ternary environment PPO uses. The practical difference is that SAC can size a
position, not just pick a side.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from arb.env.gym_env import EnvSpec, PairsTradingEnvContinuous


class SACPolicyAdapter:
    """Adapter exposing our Policy protocol over an SB3 model.

    Unlike :class:`~arb.policy.ppo.PPOPolicyAdapter` this returns a float target
    position rather than a discrete action index. The ``is_continuous`` flag is
    what tells the backtest runner to pair this policy with the continuous
    environment instead of coercing its action to an int.
    """

    is_continuous = True

    def __init__(self, model: object):
        self._model = model

    def reset(self) -> None:
        return None

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> float:
        action, _ = self._model.predict(obs, deterministic=deterministic)  # type: ignore[attr-defined]
        value = float(np.asarray(action, dtype=np.float64).flatten()[0])
        return float(np.clip(value, -1.0, 1.0))


def train_sac(
    spec: EnvSpec,
    *,
    total_timesteps: int = 200_000,
    seed: int = 42,
    learning_rate: float = 3.0e-4,
    buffer_size: int = 100_000,
    batch_size: int = 256,
    tau: float = 0.005,
    gamma: float = 0.99,
    learning_starts: int = 1_000,
    train_freq: int = 1,
    gradient_steps: int = 1,
    ent_coef: str | float = "auto",
) -> SACPolicyAdapter:
    """Train SAC if SB3 is installed; raise a clear error otherwise."""
    try:
        from stable_baselines3 import SAC  # type: ignore
        from stable_baselines3.common.vec_env import DummyVecEnv  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "stable-baselines3 + torch required for SAC training. "
            "Install with: pip install stable-baselines3 torch gymnasium"
        ) from e

    def _make() -> PairsTradingEnvContinuous:
        return PairsTradingEnvContinuous(spec, seed=seed)

    venv = DummyVecEnv([_make])
    model = SAC(
        "MlpPolicy",
        venv,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        batch_size=batch_size,
        tau=tau,
        gamma=gamma,
        learning_starts=learning_starts,
        train_freq=train_freq,
        gradient_steps=gradient_steps,
        ent_coef=ent_coef,
        seed=seed,
        # An MlpPolicy this small trains faster on CPU, and SB3 warns if left on GPU.
        device="cpu",
        verbose=0,
    )
    model.learn(total_timesteps=total_timesteps)
    return SACPolicyAdapter(model)


def save_sac(adapter: SACPolicyAdapter, path: str | Path) -> None:
    adapter._model.save(str(path))  # type: ignore[attr-defined]
