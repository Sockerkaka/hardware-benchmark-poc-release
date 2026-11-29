"""Report identity, mutation isolation, and malformed external report data."""

import json
from copy import deepcopy

import pytest

import hardware_benchmark.discovery as hardware


@pytest.fixture
def system_info() -> hardware.SystemInfo:
    return {
        "operating_system": "ExampleOS",
        "os_release": "test",
        "architecture": "example",
        "python_version": "test",
        "physical_cpu_core_count": 4,
        "logical_cpu_count": 8,
    }


@pytest.fixture
def assembled_report(system_info: hardware.SystemInfo) -> hardware.HardwareReport:
    gpu = hardware.make_device("gpu", "Example GPU")
    memory = hardware.make_device("memory", "System memory", attributes={"total_bytes": 1024})
    results: dict[hardware.DeviceType, hardware.CollectionResult] = {
        "cpu": {"status": "error", "devices": [], "message": "CPU query failed"},
        "gpu": {"status": "ok", "devices": [gpu, deepcopy(gpu)], "message": None},
        "memory": {"status": "ok", "devices": [memory], "message": None},
    }
    report = hardware.assemble_report(system_info, results)
    assert gpu["device_id"] is None
    report["devices"][0]["name"] = "Renamed"
    assert gpu["name"] == "Example GPU"
    assert report["devices"][1]["name"] == "Example GPU"
    return report


def test_report_ids_and_json_roundtrip(assembled_report: hardware.HardwareReport) -> None:
    assert [device["device_id"] for device in assembled_report["devices"]] == [
        "gpu_0",
        "gpu_1",
        "memory_0",
    ]
    assert assembled_report["collection_results"]["cpu"]["status"] == "error"
    assert assembled_report == json.loads(json.dumps(assembled_report, allow_nan=False))


def test_nested_attributes_are_independent(assembled_report: hardware.HardwareReport) -> None:
    first = assembled_report["devices"][0]
    second = assembled_report["devices"][1]
    assert first["device_type"] == "gpu" and second["device_type"] == "gpu"
    first["attributes"]["driver_name"] = "changed"
    assert second["attributes"]["driver_name"] is None


def test_duplicate_ids_are_rejected(assembled_report: hardware.HardwareReport) -> None:
    assembled_report["devices"][1]["device_id"] = "gpu_0"
    with pytest.raises(ValueError, match="unique"):
        hardware.validate_report(assembled_report)


@pytest.mark.parametrize(
    "timestamp", ["2026-01-01T00:00:00", "2026-01-01T00:00:00+01:00", "bad", ""]
)
def test_timestamp_requires_utc(assembled_report: hardware.HardwareReport, timestamp: str) -> None:
    assembled_report["collected_at"] = timestamp
    with pytest.raises(ValueError):
        hardware.validate_report(assembled_report)


def test_report_rejects_malformed_gpu_attribute(assembled_report: hardware.HardwareReport) -> None:
    # Copy into raw dictionaries to model an untrusted report, without lying to TypedDict.
    raw = hardware.require_object(assembled_report, "report")
    devices = hardware.require_list(raw["devices"], "devices").copy()
    first = hardware.require_object(devices[0], "device")
    attributes = hardware.require_object(first["attributes"], "attributes")
    attributes["integrated"] = "unknown"
    first["attributes"] = attributes
    devices[0] = first
    raw["devices"] = devices
    with pytest.raises(TypeError, match="integrated"):
        hardware.validate_report(raw)


def test_device_requires_successful_category(assembled_report: hardware.HardwareReport) -> None:
    assembled_report["collection_results"]["gpu"]["status"] = "error"
    with pytest.raises(ValueError, match="successful"):
        hardware.validate_report(assembled_report)


def test_failed_collector_cannot_supply_devices(system_info: hardware.SystemInfo) -> None:
    results: dict[hardware.DeviceType, hardware.CollectionResult] = {
        "gpu": {
            "status": "error",
            "devices": [hardware.make_device("gpu", "Example")],
            "message": "failed",
        },
    }
    with pytest.raises(ValueError, match="unsuccessful"):
        hardware.assemble_report(system_info, results)
