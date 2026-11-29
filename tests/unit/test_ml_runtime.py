"""Missing/incompatible optional runtime is explicit, never auto-installed."""

from importlib.metadata import PackageNotFoundError

import pytest

from hardware_benchmark.benchmarks import ml_runtime


def test_missing_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr(ml_runtime, "version", missing)
    with pytest.raises(ml_runtime.RuntimeUnavailable, match="Install"):
        ml_runtime.load_factory()


def test_incompatible_version(monkeypatch: pytest.MonkeyPatch) -> None:
    def old_version(name: str) -> str:
        return "0.0"

    monkeypatch.setattr(ml_runtime, "version", old_version)
    with pytest.raises(ml_runtime.RuntimeUnavailable, match="requires"):
        ml_runtime.load_factory()
