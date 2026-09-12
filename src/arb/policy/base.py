"""Policy interfaces."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Policy(Protocol):
    def predict(self, obs: np.ndarray, deterministic: bool = True) -> int | float:  # pragma: no cover
        """Return an action.

        Discrete policies return one of {0, 1, 2}; continuous ones return a target
        position in [-1, +1]. The environment's ``_action_to_position`` decides how
        to interpret it, so both satisfy this protocol.
        """
        ...

    def reset(self) -> None:  # pragma: no cover
        ...
