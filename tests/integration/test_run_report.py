"""Exercise discovery -> tiny CPU workload -> strict JSON and the CLI."""

import json
import platform
import subprocess
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import pytest

from hardware_benchmark import cli, reporting
from hardware_benchmark.benchmarks import cpu_baseline
from hardware_benchmark.storage import save_result_json
from tests.support.responses import simulated_command


@pytest.fixture
def simulated_windows(linux_gpu_sample: str) -> Iterator[None]:
    def command(arguments: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return simulated_command(arguments, linux_gpu_sample)

    with (
        patch.object(platform, "system", return_value="Windows"),
        patch.object(platform, "release", return_value="test-release"),
        patch.object(platform, "machine", return_value="test-architecture"),
        patch.object(platform, "python_version", return_value="test-python"),
        patch.object(subprocess, "run", side_effect=command),
        patch.object(psutil, "cpu_count", return_value=4),
        patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(total=1024)),
    ):
        yield


@pytest.mark.usefixtures("simulated_windows")
def test_discovery_benchmark_json_roundtrip(tmp_path: Path) -> None:
    report = reporting.collect_run(cpu_baseline.BenchmarkConfig(rows=4, columns=3, measured_runs=2))
    path: Path = tmp_path / "result.json"
    save_result_json(report, path)
    assert json.loads(path.read_text(encoding="utf-8")) == report
    assert report["schema_version"] == "1.0"
    assert report["software"]["numpy_version"] == cpu_baseline.np.__version__
    assert report["started_at"].endswith("+00:00")
    assert report["benchmark"]["status"] == "ok"
    assert {device["device_type"] for device in report["hardware"]["devices"]} == {
        "cpu",
        "gpu",
        "memory",
    }
    result = report["benchmark"]["result"]
    assert result is not None
    assert result["actual_device"] == "cpu"
    assert result["estimated_array_working_bytes"] == 192


@pytest.mark.usefixtures("simulated_windows")
def test_validation_failure_preserves_metadata_and_request() -> None:
    with patch.object(cpu_baseline, "run_workload", return_value=float("nan")):
        report = reporting.collect_run(cpu_baseline.BenchmarkConfig(rows=2, columns=2))
    assert report["benchmark"]["status"] == "error"
    assert report["benchmark"]["result"] is None
    assert report["benchmark"]["error"]
    assert report["requested_configuration"]["rows"] == 2
    assert report["hardware"]["devices"]


@pytest.mark.usefixtures("simulated_windows")
def test_cli_writes_one_result(tmp_path: Path) -> None:
    status: int = cli.main(["--rows", "2", "--columns", "3", "--output-dir", str(tmp_path)])
    assert status == 0
    assert len(list(tmp_path.glob("cpu-baseline-*.json"))) == 1


@pytest.mark.usefixtures("simulated_windows")
def test_cli_reports_benchmark_failure_with_nonzero_exit(tmp_path: Path) -> None:
    with patch.object(cpu_baseline, "run_workload", return_value=float("nan")):
        status: int = cli.main(["--rows", "2", "--columns", "2", "--output-dir", str(tmp_path)])
    assert status == 1
    assert len(list(tmp_path.glob("cpu-baseline-*.json"))) == 1


def test_cli_rejects_invalid_options_before_discovery() -> None:
    with patch.object(cli, "collect_run") as collect:
        with pytest.raises(SystemExit) as error:
            cli.main(["--rows", "0"])
    assert error.value.code == 2
    collect.assert_not_called()


@pytest.mark.usefixtures("simulated_windows")
def test_discovery_failure_remains_visible_in_run_report() -> None:
    with patch.object(subprocess, "run", side_effect=FileNotFoundError("tool unavailable")):
        report = reporting.collect_run(cpu_baseline.BenchmarkConfig(rows=2, columns=2))
    assert report["hardware"]["collection_results"]["cpu"]["status"] == "error"
    assert report["benchmark"]["status"] == "ok"
    assert any("cpu discovery: error" in warning for warning in report["warnings"])
