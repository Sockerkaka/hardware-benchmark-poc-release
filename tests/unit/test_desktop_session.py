"""Desktop session lifecycle and crash-preservation contract."""

import json
from pathlib import Path

import pytest

from hardware_benchmark.desktop.session import (
    failure_reports,
    finish,
    new_session,
    progress,
    read_message,
    read_outcome,
)


def test_unique_directories_and_terminal_reports(tmp_path: Path) -> None:
    first, second = new_session(tmp_path), new_session(tmp_path)
    assert first != second
    assert (first / "session.json").is_file()
    progress(first, "Training")
    assert read_message(first) == "Training"
    progress(first, "Evaluation")
    assert read_message(first) == "Evaluation"
    failure_reports(first, "cancelled", "Stopped <before> fit")
    assert "&lt;before&gt;" in (first / "report.html").read_text(encoding="utf-8")
    finish(first, "cancelled", "Stopped")
    assert read_outcome(first)["status"] == "cancelled"


def test_failure_reports_do_not_overwrite_existing_evidence(tmp_path: Path) -> None:
    path = new_session(tmp_path)
    (path / "report.html").write_text("original", encoding="utf-8")
    failure_reports(path, "failed", "Write error")
    assert (path / "report.html").read_text() == "original"
    assert (path / "report.md").exists()
    with pytest.raises(FileExistsError):
        finish(path, "failed", "first")
        finish(path, "failed", "second")


@pytest.mark.parametrize(
    "value", [{}, [], {"status": "running", "message": "x"}, {"status": "completed", "message": 4}]
)
def test_invalid_outcome(value: object, tmp_path: Path) -> None:
    (tmp_path / "outcome.json").write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises((TypeError, ValueError)):
        read_outcome(tmp_path)


def test_bounded_progress(tmp_path: Path) -> None:
    (tmp_path / "progress.json").write_text("x" * 8193, encoding="utf-8")
    with pytest.raises(ValueError, match="large"):
        read_message(tmp_path)
