"""End-to-end worker integration with controlled models, plus the real child process."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from hardware_benchmark.desktop.session import new_session, read_outcome
from hardware_benchmark.desktop.worker import run_worker
from hardware_benchmark.experiments.rf_comparison import compare
from hardware_benchmark.reports.rf_validation import items, obj
from tests.integration.test_rf_comparison import simulation as simulation


def test_worker_produces_all_reports(tmp_path: Path, simulation: None) -> None:
    path = new_session(tmp_path)
    assert run_worker(path) == 0
    assert read_outcome(path)["status"] == "completed"
    assert all(
        (path / name).exists()
        for name in ("report.html", "report.md", "benchmark_results.json", "evidence/manifest.json")
    )


def test_cancel_before_work_is_not_success(tmp_path: Path) -> None:
    path = new_session(tmp_path)
    (path / "cancel.request").touch()
    assert run_worker(path) == 2
    assert read_outcome(path)["status"] == "cancelled"
    assert all(
        (path / name).exists() for name in ("report.html", "report.md", "benchmark_results.json")
    )


def test_cancellation_between_stages_preserves_fit(tmp_path: Path, simulation: None) -> None:
    events: list[str] = []

    def progress(phase: str) -> None:
        events.append(phase)
        if phase == "1024:prediction":
            raise KeyboardInterrupt

    summary = compare(tmp_path / "evidence", "simulated", "test", progress_callback=progress)
    cases = [obj(case) for case in items(summary["cases"])]
    assert [case["status"] for case in cases] == ["interrupted", "not_run", "not_run"]
    assert "training" in obj(cases[0]["stages"])
    assert "prediction" not in obj(cases[0]["stages"])
    assert "1024:training" in events


@pytest.mark.ml
def test_real_worker_process(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    path = new_session(tmp_path)
    source = Path(__file__).resolve().parents[2] / "src"
    environment = dict(os.environ, PYTHONPATH=str(source))
    result = subprocess.run(
        [sys.executable, "-m", "hardware_benchmark.desktop", "--worker", str(path)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr + (path / "worker-details.log").read_text(
        encoding="utf-8"
    )
    assert read_outcome(path)["status"] == "completed"
