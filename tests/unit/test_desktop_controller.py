"""Single-worker ownership, cancellation, crash/exit reconciliation and durable outputs."""

from pathlib import Path

import pytest

from hardware_benchmark.desktop import controller as module
from hardware_benchmark.desktop.controller import Controller
from hardware_benchmark.desktop.session import failure_reports, finish


class Process:
    def __init__(self) -> None:
        self.code: int | None = None
        self.reaped = False

    def poll(self) -> int | None:
        return self.code

    def wait(self) -> int:
        assert self.code is not None
        self.reaped = True
        return self.code

    def terminate(self) -> None:
        self.code = -15


@pytest.fixture
def process(monkeypatch: pytest.MonkeyPatch) -> Process:
    child = Process()

    def spawn(*args: object, **kwargs: object) -> Process:
        return child

    monkeypatch.setattr(module.subprocess, "Popen", spawn)
    return child


def test_duplicate_start_and_graceful_completion(tmp_path: Path, process: Process) -> None:
    manager = Controller()
    path = manager.start(tmp_path)
    with pytest.raises(RuntimeError, match="already"):
        manager.start(tmp_path)
    assert manager.active
    failure_reports(path, "partial", "controlled fixture")
    finish(path, "partial", "controlled fixture")
    process.code = 1
    assert manager.poll() == "controlled fixture"
    assert not manager.active and process.reaped and manager.log is None
    assert manager.start(tmp_path) != path


def test_cancel_and_force_stop_preserve_files(tmp_path: Path, process: Process) -> None:
    manager = Controller()
    path = manager.start(tmp_path)
    (path / "earlier.json").write_text("saved", encoding="utf-8")
    manager.cancel()
    assert (path / "cancel.request").exists()
    assert "Cancellation requested" in manager.poll()
    manager.stop_now()
    manager.poll()
    assert manager.outcome is not None and manager.outcome["status"] == "cancelled"
    assert (path / "earlier.json").read_text() == "saved"
    assert all(
        (path / name).exists() for name in ("report.html", "report.md", "benchmark_results.json")
    )


@pytest.mark.parametrize("damage", ["crash", "missing_reports", "bad_exit", "malformed"])
def test_worker_success_is_not_assumed(tmp_path: Path, process: Process, damage: str) -> None:
    manager = Controller()
    path = manager.start(tmp_path)
    process.code = 0
    if damage in ("missing_reports", "bad_exit"):
        finish(path, "completed", "claimed success")
    if damage == "bad_exit":
        failure_reports(path, "failed", "fixture")
        process.code = 8
    if damage == "malformed":
        (path / "outcome.json").write_text("[]", encoding="utf-8")
    manager.poll()
    assert manager.outcome is not None and manager.outcome["status"] == "failed"


def test_spawn_failure_is_visible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("Cannot launch")

    monkeypatch.setattr(module.subprocess, "Popen", fail)
    manager = Controller()
    with pytest.raises(OSError):
        manager.start(tmp_path)
    assert manager.outcome is not None and manager.outcome["status"] == "failed"
    assert not manager.active and manager.log is None


def test_crash_with_unwritable_reports_still_finishes(
    tmp_path: Path, process: Process, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = Controller()
    manager.start(tmp_path)

    def cannot_save(*args: object, **kwargs: object) -> None:
        raise OSError("Disk full")

    monkeypatch.setattr(module, "failure_reports", cannot_save)
    process.code = 9
    assert "Could not save final files" in manager.poll()
    assert manager.outcome is not None and manager.outcome["status"] == "failed"
    assert not manager.active and manager.log is None and process.reaped
