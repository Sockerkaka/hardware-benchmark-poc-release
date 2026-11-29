"""Command selection, supported systems, and recoverable collection failures."""

import os
import subprocess
from collections.abc import Sequence
from unittest.mock import patch

import pytest

import hardware_benchmark.discovery as hardware
from tests.support.responses import json_process, simulated_command


@pytest.mark.parametrize("system", ["Windows", "Linux", "Darwin"])
@pytest.mark.parametrize("category", ["cpu", "gpu"])
def test_os_dispatch(system: str, category: str, linux_gpu_sample: str) -> None:
    def command(arguments: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if arguments[0] == "lscpu":
            assert kwargs["env"] == dict(os.environ, LC_ALL="C")
        return simulated_command(arguments, linux_gpu_sample)

    discover = hardware.discover_cpus if category == "cpu" else hardware.discover_gpus
    with patch.object(subprocess, "run", side_effect=command) as runner:
        result = discover(system)
    assert result["status"] == "ok"
    assert result["devices"]
    assert runner.call_count == 1


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("missing command"),
        subprocess.TimeoutExpired("example", 20),
        subprocess.CalledProcessError(1, "example", stderr="example failure"),
    ],
)
def test_command_failures_become_collection_errors(error: Exception) -> None:
    with patch.object(subprocess, "run", side_effect=error):
        for discover in (hardware.discover_cpus, hardware.discover_gpus):
            result = discover("Windows")
            assert result["status"] == "error"
            assert result["devices"] == []
            assert result["message"]


@pytest.mark.parametrize(
    "response",
    [
        subprocess.CompletedProcess([], 0, stdout="not JSON", stderr=""),
        json_process([{"Name": 123}]),
    ],
)
def test_malformed_external_data_is_recoverable(response: subprocess.CompletedProcess[str]) -> None:
    with patch.object(subprocess, "run", return_value=response):
        assert hardware.discover_cpus("Windows")["status"] == "error"
        assert hardware.discover_gpus("Windows")["status"] == "error"


def test_empty_gpu_collection_is_not_a_failure() -> None:
    with patch.object(subprocess, "run", return_value=json_process([])):
        assert hardware.discover_gpus("Windows") == {"status": "ok", "devices": [], "message": None}


def test_unsupported_os_does_not_run_a_command() -> None:
    with patch.object(subprocess, "run") as runner:
        assert hardware.discover_cpus("ExampleOS")["status"] == "unsupported"
        assert hardware.discover_gpus("ExampleOS")["status"] == "unsupported"
    runner.assert_not_called()


@pytest.mark.parametrize("error", [TypeError("programming error"), ValueError("programming error")])
def test_unrelated_programming_errors_surface(error: Exception) -> None:
    def broken_collector() -> list[hardware.Device]:
        raise error

    with pytest.raises(type(error), match="programming error"):
        hardware.collect_devices(broken_collector, "cpu", "Windows")
