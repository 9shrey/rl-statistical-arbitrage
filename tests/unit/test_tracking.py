"""MLflow tracking.

``MlflowConfig`` shipped in the config schema but nothing read it, so
``mlflow.enabled: true`` recorded nothing. These tests pin the contract that
replaced it: disabled is a real no-op, enabled actually writes a run, and
enabled-without-mlflow fails loudly instead of silently doing nothing.
"""
from __future__ import annotations

import re
import sys

import pytest

from arb.config.schema import MlflowConfig
from arb.tracking import NullTracker, start_tracking


def test_disabled_yields_a_null_tracker() -> None:
    with start_tracking(MlflowConfig(enabled=False)) as tracker:
        assert isinstance(tracker, NullTracker)
        assert tracker.enabled is False


def test_disabled_never_imports_mlflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """The dependency is an optional extra; disabled tracking must not need it."""
    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    with start_tracking(MlflowConfig(enabled=False)) as tracker:
        tracker.log_params({"a": 1})
        tracker.log_metrics({"b": 2.0})
        tracker.log_artifact("does-not-exist.json")
    assert "mlflow" not in sys.modules


def test_disabled_writes_nothing_to_disk(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with start_tracking(MlflowConfig(enabled=False)) as tracker:
        tracker.log_metrics({"sharpe": 1.0})
    assert list(tmp_path.iterdir()) == []


def test_enabled_without_mlflow_raises_rather_than_degrading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tracking flag that quietly does nothing is the bug being fixed."""
    import builtins

    real_import = builtins.__import__

    def _blocked(name, *args, **kwargs):
        if name == "mlflow":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "mlflow", raising=False)
    monkeypatch.setattr(builtins, "__import__", _blocked)

    with (
        pytest.raises(RuntimeError, match=re.escape("mlflow.enabled is true")),
        start_tracking(MlflowConfig(enabled=True)),
    ):
        pass


def test_enabled_records_params_metrics_and_artifacts(tmp_path) -> None:
    """The end-to-end contract: a real run tree appears on disk."""
    pytest.importorskip("mlflow")
    import mlflow

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg = MlflowConfig(enabled=True, tracking_uri=uri, experiment="test_exp")

    artifact = tmp_path / "metrics.json"
    artifact.write_text('{"ok": true}', encoding="utf-8")

    with start_tracking(cfg, run_name="unit-test-run") as tracker:
        assert tracker.enabled is True
        tracker.log_params({"algo": "sac", "symbols": ["AAA", "BBB"], "seed": 42})
        tracker.log_metrics({"mean_sharpe": 1.25, "mean_total_return": 0.1})
        tracker.log_artifact(artifact)

    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("test_exp")
    assert exp is not None
    runs = client.search_runs([exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.params["algo"] == "sac"
    assert run.data.params["symbols"] == "AAA,BBB"
    assert run.data.metrics["mean_sharpe"] == pytest.approx(1.25)
    assert "metrics.json" in [f.path for f in client.list_artifacts(run.info.run_id)]


def test_non_finite_metrics_are_dropped(tmp_path) -> None:
    """NaN Sharpe on a degenerate fold must not abort the whole run."""
    pytest.importorskip("mlflow")
    import mlflow

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg = MlflowConfig(enabled=True, tracking_uri=uri, experiment="nan_exp")
    with start_tracking(cfg) as tracker:
        tracker.log_metrics({"good": 1.0, "bad": float("nan"), "inf": float("inf")})

    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("nan_exp")
    run = client.search_runs([exp.experiment_id])[0]
    assert run.data.metrics["good"] == pytest.approx(1.0)
    assert "bad" not in run.data.metrics
    assert "inf" not in run.data.metrics
