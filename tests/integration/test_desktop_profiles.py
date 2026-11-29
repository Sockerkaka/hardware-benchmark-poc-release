"""Desktop profile lifecycle and real owned source-worker integration."""

import time
from pathlib import Path

import pytest

from hardware_benchmark.desktop import custom_controller as module
from hardware_benchmark.desktop.custom_controller import CustomController
from hardware_benchmark.desktop.profiles import ProfileEditor
from hardware_benchmark.experiments.rf_profiles import load_profile, read_json
from hardware_benchmark.reports.rf_validation import items, obj


def finish(controller: CustomController) -> None:
    deadline = time.monotonic() + 45
    while controller.active and time.monotonic() < deadline:
        controller.poll()
        time.sleep(0.02)
    if controller.active:
        controller.stop_now()
        raise AssertionError("Owned worker did not finish in test budget")
    assert controller.outcome is not None


def test_profile_preview_persistence_and_invalid_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    editor = ProfileEditor()
    editor.update("Custom", [1024, 4096], 3)
    plan = editor.preview()
    assert len(plan.slots) == 6
    first = editor.save()
    second = editor.save()
    assert first.parent == tmp_path / "HardwareBenchmark/Profiles"
    assert first != second
    assert load_profile(first) == editor.profile
    before = first.read_bytes()
    with pytest.raises(FileExistsError):
        editor.save(first)
    assert first.read_bytes() == before
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"format":"rf_experiment_profile","version":"9"}')
    with pytest.raises(ValueError):
        editor.load(invalid)
    assert editor.profile == load_profile(first) and editor.plan is None
    editor.load(first)
    assert editor.preview() == plan
    editor.update("Changed", [1024], 1)
    assert editor.plan is None and len(plan.slots) == 6


def test_unwritable_profile_storage_keeps_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hardware_benchmark.desktop import profiles

    editor = ProfileEditor()
    original = editor.profile

    def denied(*args: object, **kwargs: object) -> None:
        raise PermissionError("Simulated unwritable profile directory")

    monkeypatch.setattr(profiles, "save_profile", denied)
    with pytest.raises(PermissionError):
        editor.save(tmp_path / "profile.json")
    assert editor.profile == original


@pytest.mark.ml
def test_native_controller_snapshot_and_reports(tmp_path: Path) -> None:
    editor = ProfileEditor()
    editor.update("Snapshot", [1024], 1)
    plan = editor.preview()
    controller = CustomController()
    output = controller.start(tmp_path / "path with spaces", plan)
    with pytest.raises(RuntimeError, match="already"):
        controller.start(tmp_path, plan)
    editor.update("Changed after start", [4096], 3)
    finish(controller)
    assert controller.outcome is not None and controller.outcome["status"] == "completed"
    assert obj(read_json(output / "evidence/plan.json")) == plan.wire()
    assert obj(read_json(output / "request.json"))["version"] == "2.0"
    assert obj(read_json(output / "reports/summary.json"))["coverage"] == {"ok": 1}
    assert (output / "reports/report.html").is_file()


@pytest.mark.parametrize("force", [False, True])
def test_native_controller_cancellation(tmp_path: Path, force: bool) -> None:
    editor = ProfileEditor()
    editor.update("Cancel", [1024, 4096], 3)
    controller = CustomController()
    output = controller.start(tmp_path, editor.preview())
    controller.stop_now() if force else controller.cancel()
    finish(controller)
    assert controller.outcome is not None and controller.outcome["status"] == "cancelled"
    summary = obj(read_json(output / "reports/summary.json"))
    trials = items(summary["trials"])
    assert len(trials) == 6
    assert (output / "evidence/plan.json").exists()


def test_launch_failure_has_terminal_outcome_and_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(*args: object, **kwargs: object) -> None:
        raise OSError("Simulated child launch failure")

    monkeypatch.setattr(module.RFSupervisor, "start", denied)
    controller = CustomController()
    output = controller.start(tmp_path, ProfileEditor().preview())
    finish(controller)
    assert controller.outcome is not None and controller.outcome["status"] == "failed"
    assert "launch failure" in controller.outcome["message"]
    assert (output / "request.json").exists()
    assert (output / "desktop-error.log").exists()


def test_frozen_routing_rejected_before_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unsupported(path: Path) -> list[str]:
        raise RuntimeError("Packaged custom dispatch is not implemented")

    monkeypatch.setattr(module, "worker_command", unsupported)
    controller = CustomController()
    with pytest.raises(RuntimeError, match="Packaged"):
        controller.start(tmp_path, ProfileEditor().preview())
    assert list(tmp_path.iterdir()) == [] and not controller.active


def test_output_storage_failure_is_retryable(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("Keep me", encoding="utf-8")
    controller = CustomController()
    with pytest.raises(OSError):
        controller.start(blocked, ProfileEditor().preview())
    assert not controller.active and blocked.read_text() == "Keep me"


@pytest.mark.ml
def test_report_failure_preserves_completed_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(*args: object, **kwargs: object) -> None:
        raise PermissionError("Simulated report storage failure")

    monkeypatch.setattr(module, "export", denied)
    editor = ProfileEditor()
    editor.update("Failure", [1024], 1)
    controller = CustomController()
    path = controller.start(tmp_path, editor.preview())
    finish(controller)
    assert controller.outcome is not None and controller.outcome["status"] == "failed"
    assert (path / "evidence/trial-1.json.commit").is_file()
    assert (path / "desktop-error.log").is_file()
