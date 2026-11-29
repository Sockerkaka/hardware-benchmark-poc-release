"""OS-visible system memory rather than individual physical modules."""

from types import SimpleNamespace
from unittest.mock import patch

import psutil

import hardware_benchmark.discovery as hardware


def test_memory_total_is_reported_in_bytes() -> None:
    with patch.object(psutil, "virtual_memory", return_value=SimpleNamespace(total=1024)):
        result = hardware.discover_memory()
    assert result["status"] == "ok"
    device = result["devices"][0]
    assert device["device_type"] == "memory"
    assert device["attributes"] == {"memory_role": "system", "total_bytes": 1024}


def test_memory_query_failure_is_reported() -> None:
    with patch.object(psutil, "virtual_memory", side_effect=OSError("memory query failed")):
        assert hardware.discover_memory()["status"] == "error"
