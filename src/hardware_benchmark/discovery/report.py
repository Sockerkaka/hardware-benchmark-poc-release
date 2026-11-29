"""Hardware discovery: report."""

import json
import platform
from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import psutil

from .cpu import discover_cpus
from .devices import validate_device
from .gpu import discover_gpus
from .memory import discover_memory
from .models import (
    CollectionResult,
    CollectionStatus,
    Device,
    DeviceType,
    HardwareReport,
    SystemInfo,
)
from .validation import (
    FieldValueError,
    optional_count,
    optional_text,
    require_device_type,
    require_keys,
    require_list,
    require_object,
    require_status,
    require_text,
)


def validate_report(value: object) -> None:
    """Validate external report structure, relationships, and strict JSON safety."""
    report: dict[str, object] = require_object(value, "report")
    require_keys(
        report,
        {"schema_version", "collected_at", "system", "devices", "collection_results"},
        "report",
    )
    if report["schema_version"] != "0.1":
        raise FieldValueError("Unsupported schema version.")
    timestamp: str = require_text(report["collected_at"], "collected_at")
    try:
        stamp: datetime = datetime.fromisoformat(timestamp)
    except ValueError as error:
        raise FieldValueError("collected_at must be an ISO 8601 timestamp.") from error
    if stamp.utcoffset() != timedelta(0):
        raise FieldValueError("Collection timestamp must include UTC timezone information.")
    system: dict[str, object] = require_object(report["system"], "system")
    require_keys(
        system,
        {
            "operating_system",
            "os_release",
            "architecture",
            "python_version",
            "physical_cpu_core_count",
            "logical_cpu_count",
        },
        "system",
    )
    for key in ("operating_system", "os_release", "architecture", "python_version"):
        require_text(system[key], key)
    for key in ("physical_cpu_core_count", "logical_cpu_count"):
        optional_count(system[key], key)
    results: dict[str, object] = require_object(report["collection_results"], "collection_results")
    statuses: dict[DeviceType, CollectionStatus] = {}
    for key, raw_outcome in results.items():
        category: DeviceType = require_device_type(key)
        outcome: dict[str, object] = require_object(raw_outcome, f"{key} outcome")
        require_keys(outcome, {"status", "message"}, "collection outcome")
        statuses[category] = require_status(outcome["status"])
        optional_text(outcome["message"], "message")
    seen: set[str] = set()
    for raw_device in require_list(report["devices"], "devices"):
        validate_device(raw_device)
        device: dict[str, object] = require_object(raw_device, "device")
        identifier: str = require_text(device["device_id"], "device_id")
        if identifier in seen:
            raise FieldValueError("Device IDs must be unique.")
        seen.add(identifier)
        category = require_device_type(device["device_type"])
        if statuses.get(category) != "ok":
            raise FieldValueError("Device lacks a successful collection result.")
    json.dumps(report, allow_nan=False)


def discover_system() -> SystemInfo:
    """Keep system-wide counts separate from per-package CPU counts."""
    return {
        "operating_system": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "physical_cpu_core_count": optional_count(psutil.cpu_count(logical=False)),
        "logical_cpu_count": optional_count(psutil.cpu_count(logical=True)),
    }


def assemble_report(
    system_info: SystemInfo,
    collection_results: Mapping[DeviceType, CollectionResult],
    collected_at: str | None = None,
) -> HardwareReport:
    timestamp: str = datetime.now(UTC).isoformat() if collected_at is None else collected_at
    report: HardwareReport = {
        "schema_version": "0.1",
        "collected_at": timestamp,
        "system": deepcopy(system_info),
        "devices": [],
        "collection_results": {},
    }
    for category, outcome in collection_results.items():
        require_device_type(category)
        status: CollectionStatus = require_status(outcome["status"])
        if status != "ok" and outcome["devices"]:
            raise FieldValueError("An unsuccessful collector must not supply devices.")
        report["collection_results"][category] = {"status": status, "message": outcome["message"]}
        for index, original in enumerate(outcome["devices"]):
            device: Device = deepcopy(original)
            if device["device_type"] != category:
                raise FieldValueError("Collector category does not match device type.")
            device["device_id"] = f"{category}_{index}"
            report["devices"].append(device)
    validate_report(report)
    return report


def collect_report() -> HardwareReport:
    started_at: str = datetime.now(UTC).isoformat()
    system_info: SystemInfo = discover_system()
    operating_system: str = system_info["operating_system"]
    results: dict[DeviceType, CollectionResult] = {
        "cpu": discover_cpus(operating_system),
        "gpu": discover_gpus(operating_system),
        "memory": discover_memory(),
    }
    return assemble_report(system_info, results, started_at)
