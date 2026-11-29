"""Simulated multi-component discovery; no foreign OS tools or hardware needed."""

import json
import platform
import subprocess
from collections.abc import Sequence
from types import SimpleNamespace
from unittest.mock import patch

import psutil
import pytest

import hardware_benchmark.discovery as hardware
from tests.support.responses import simulated_command


@pytest.mark.parametrize("system", ["Windows", "Linux", "Darwin", "ExampleOS"])
def test_complete_report(system: str, linux_gpu_sample: str) -> None:
    def command(arguments: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return simulated_command(arguments, linux_gpu_sample)

    def cpu_count(logical: bool = True) -> int:
        return 8 if logical else 4

    with (
        patch.object(platform, "system", return_value=system),
        patch.object(platform, "release", return_value="test-release"),
        patch.object(platform, "machine", return_value="test-architecture"),
        patch.object(platform, "python_version", return_value="test-python"),
        patch.object(subprocess, "run", side_effect=command),
        patch.object(psutil, "cpu_count", side_effect=cpu_count),
        patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(total=17179869184)),
    ):
        report = hardware.collect_report()
    hardware.validate_report(report)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["system"]["physical_cpu_core_count"] == 4
    if system == "ExampleOS":
        assert report["collection_results"]["cpu"]["status"] == "unsupported"
        assert report["collection_results"]["gpu"]["status"] == "unsupported"
        assert len(report["devices"]) == 1
    else:
        assert all(outcome["status"] == "ok" for outcome in report["collection_results"].values())
        cpu = next(device for device in report["devices"] if device["device_type"] == "cpu")
        assert cpu["attributes"]["physical_core_count"] == (4 if system == "Windows" else None)
    ids = [device["device_id"] for device in report["devices"]]
    assert len(ids) == len(set(ids))


def test_cpu_failure_preserves_gpu_and_memory(linux_gpu_sample: str) -> None:
    def command(arguments: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "Win32_Processor" in arguments[-1]:
            raise subprocess.CalledProcessError(1, arguments, stderr="Simulated CPU access denied")
        return simulated_command(arguments, linux_gpu_sample)

    with (
        patch.object(platform, "system", return_value="Windows"),
        patch.object(platform, "release", return_value="test-release"),
        patch.object(platform, "machine", return_value="test-architecture"),
        patch.object(platform, "python_version", return_value="test-python"),
        patch.object(subprocess, "run", side_effect=command),
        patch.object(psutil, "cpu_count", return_value=None),
        patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(total=1024)),
    ):
        report = hardware.collect_report()
    assert report["collection_results"]["cpu"] == {
        "status": "error",
        "message": "Simulated CPU access denied",
    }
    assert {device["device_type"] for device in report["devices"]} == {"gpu", "memory"}
