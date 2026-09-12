"""MLflow experiment tracking.

``MlflowConfig`` existed in the config schema from the start but nothing ever read
it, so ``mlflow.enabled: true`` was a flag with no effect and no run was ever
recorded. This module is what makes it real.

Disabled is the default and is a genuine no-op: :func:`start_tracking` yields a
:class:`NullTracker` and ``mlflow`` is never imported, so the dependency stays
optional. Enabled-but-not-installed raises rather than degrading silently — a
tracking flag that quietly does nothing is the bug this module exists to fix.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from arb.config.schema import MlflowConfig


class Tracker(Protocol):
    def log_params(self, params: Mapping[str, Any]) -> None: ...
    def log_metrics(self, metrics: Mapping[str, float]) -> None: ...
    def log_artifact(self, path: str | Path) -> None: ...


class NullTracker:
    """Does nothing, successfully. Used whenever tracking is disabled."""

    enabled = False

    def log_params(self, params: Mapping[str, Any]) -> None:
        return None

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        return None

    def log_artifact(self, path: str | Path) -> None:
        return None


class MlflowTracker:
    """Thin wrapper over the active MLflow run."""

    enabled = True

    def __init__(self, mlflow_module: Any):
        self._mlflow = mlflow_module

    def log_params(self, params: Mapping[str, Any]) -> None:
        # MLflow stringifies params anyway; flatten nested values so a dict of
        # hyperparameters does not arrive as one unreadable blob.
        self._mlflow.log_params({k: _stringify(v) for k, v in params.items()})

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        clean = {k: float(v) for k, v in metrics.items() if _is_finite_number(v)}
        if clean:
            self._mlflow.log_metrics(clean)

    def log_artifact(self, path: str | Path) -> None:
        p = Path(path)
        if p.exists():
            self._mlflow.log_artifact(str(p))


def _stringify(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(v) for v in value)
    return str(value)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value == value and value not in (float("inf"), float("-inf"))


@contextmanager
def start_tracking(cfg: MlflowConfig, *, run_name: str | None = None) -> Iterator[Tracker]:
    """Yield a tracker for the duration of a run.

    Raises if tracking is enabled but mlflow is not installed, rather than
    silently downgrading to a no-op.
    """
    if not cfg.enabled:
        yield NullTracker()
        return

    try:
        import mlflow  # type: ignore
    except Exception as e:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "mlflow.enabled is true but mlflow is not installed. "
            'Install with: pip install -e ".[viz]"'
        ) from e

    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment)
    with mlflow.start_run(run_name=run_name):
        yield MlflowTracker(mlflow)
