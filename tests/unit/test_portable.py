"""Frozen routing simulated here; extracted execution has separate native evidence."""

from pathlib import Path

import pytest

from hardware_benchmark import portable
from hardware_benchmark.experiments import rf_supervisor


@pytest.mark.parametrize("executable", ["HardwareBenchmark.exe", "HardwareBenchmarkCLI.exe"])
def test_both_frozen_launchers_route_owned_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, executable: str
) -> None:
    monkeypatch.setattr(rf_supervisor.sys, "frozen", True, raising=False)
    monkeypatch.setattr(rf_supervisor.sys, "executable", str(tmp_path / executable))
    assert rf_supervisor.worker_command(tmp_path) == [
        str(tmp_path / executable),
        "--rf-worker",
        str(tmp_path.resolve()),
    ]


def test_console_routes_to_public_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from hardware_benchmark import cli

    received: list[str] = []

    def main(args: list[str]) -> int:
        received.extend(args)
        return 2

    monkeypatch.setattr(cli, "main", main)
    assert portable.main(["rf-profile", "validate", "missing"], console=True) == 2
    assert received == ["rf-profile", "validate", "missing"]


def test_gui_routes_to_existing_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    from hardware_benchmark.desktop import __main__ as desktop

    received: list[str] = []

    def main(args: list[str]) -> int:
        received.extend(args)
        return 0

    monkeypatch.setattr(desktop, "main", main)
    assert portable.main(["--worker", "session"], console=False) == 0
    assert received == ["--worker", "session"]


def test_private_rf_worker_logs_without_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hardware_benchmark.experiments import rf_worker

    received: list[str] = []

    def main(args: list[str]) -> int:
        received.extend(args)
        print("simulated worker diagnostic")
        return 1

    monkeypatch.setattr(rf_worker, "main", main)
    assert portable.main(["--rf-worker", str(tmp_path)], console=False) == 1
    assert received == [str(tmp_path)]
    assert "simulated worker" in (tmp_path / "frozen-worker.log").read_text()
    assert portable.main(["--rf-worker"], console=True) == 2
