"""Hardware discovery: cpu."""

import os
import platform
from collections.abc import Callable, Sequence

from .commands import collect_devices, run_json_command
from .devices import make_device
from .models import CollectionResult, CpuDevice, Device
from .validation import (
    FieldValueError,
    fallback_name,
    optional_count,
    optional_text,
    records_from_json,
    require_text,
)


def parse_cpus_windows(data: object) -> list[CpuDevice]:
    devices: list[CpuDevice] = []
    for record in records_from_json(data, allow_single=True):
        if (
            not {"Name", "Manufacturer", "NumberOfCores", "NumberOfLogicalProcessors"}
            & record.keys()
        ):
            raise FieldValueError("Windows CPU record has no recognized properties.")
        devices.append(
            make_device(
                "cpu",
                name=optional_text(record.get("Name"), "CPU Name"),
                manufacturer=optional_text(record.get("Manufacturer"), "Manufacturer"),
                sources=["windows_cim"],
                attributes={
                    "scope": "package",
                    "physical_core_count": optional_count(record.get("NumberOfCores")),
                    "logical_processor_count": optional_count(
                        record.get("NumberOfLogicalProcessors")
                    ),
                },
            )
        )
    return devices


def discover_cpus_windows() -> list[CpuDevice]:
    command: str = "\n    $ErrorActionPreference = 'Stop'\n    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n    $devices = @(\n        Get-CimInstance -ClassName Win32_Processor |\n            Select-Object Name, Manufacturer, NumberOfCores, NumberOfLogicalProcessors\n    )\n    ConvertTo-Json -InputObject $devices -Depth 3 -Compress\n    "
    return parse_cpus_windows(
        run_json_command(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command])
    )


def parse_cpus_linux(data: object) -> list[CpuDevice]:
    rows: list[dict[str, object]] = records_from_json(data, section="lscpu")
    if not rows:
        return []
    fields: dict[str, object] = {}

    def visit(items: object) -> None:
        for row in records_from_json(items):
            label: str = require_text(row.get("field"), "lscpu field label")
            fields[label.rstrip(":").strip()] = row.get("data")
            if "children" in row:
                visit(row["children"])

    visit(rows)
    name: str = require_text(fields.get("Model name"), "lscpu Model name")
    return [
        make_device(
            "cpu",
            name=name,
            manufacturer=optional_text(fields.get("Vendor ID"), "Vendor ID"),
            sources=["linux_lscpu"],
            attributes={"scope": "system_summary"},
        )
    ]


def discover_cpus_linux() -> list[CpuDevice]:
    environment: dict[str, str] = dict(os.environ, LC_ALL="C")
    return parse_cpus_linux(run_json_command(["lscpu", "-J"], env=environment))


def parse_cpus_darwin(data: object) -> list[CpuDevice]:
    records: list[dict[str, object]] = records_from_json(data, section="SPHardwareDataType")
    if len(records) != 1:
        raise FieldValueError("Expected one macOS hardware summary record.")
    name: str = fallback_name(records[0], "chip_type", "cpu_type")
    return [
        make_device(
            "cpu",
            name=name,
            sources=["darwin_system_profiler"],
            attributes={"scope": "system_summary"},
        )
    ]


def discover_cpus_darwin() -> list[CpuDevice]:
    return parse_cpus_darwin(
        run_json_command(["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"], timeout=60)
    )


def discover_cpus(operating_system: str | None = None) -> CollectionResult:
    system: str = platform.system() if operating_system is None else operating_system
    collectors: dict[str, Callable[[], Sequence[Device]]] = {
        "Windows": discover_cpus_windows,
        "Linux": discover_cpus_linux,
        "Darwin": discover_cpus_darwin,
    }
    return collect_devices(collectors.get(system), "cpu", system)
