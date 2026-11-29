"""Hardware discovery: gpu."""

import platform
import re
import subprocess
from collections.abc import Callable, Sequence

from .commands import collect_devices, run_json_command
from .devices import make_device
from .models import CollectionResult, Device, GpuDevice
from .validation import FieldValueError, optional_text, records_from_json, require_text


def parse_gpus_windows(data: object) -> list[GpuDevice]:
    devices: list[GpuDevice] = []
    for record in records_from_json(data, allow_single=True):
        if not {"Name", "DriverVersion", "AdapterCompatibility"} & record.keys():
            raise FieldValueError("Windows GPU record has no recognized properties.")
        devices.append(
            make_device(
                "gpu",
                name=optional_text(record.get("Name"), "GPU Name"),
                manufacturer=optional_text(
                    record.get("AdapterCompatibility"), "AdapterCompatibility"
                ),
                sources=["windows_cim"],
                attributes={"driver_version": record.get("DriverVersion")},
            )
        )
    return devices


def discover_gpus_windows() -> list[GpuDevice]:
    command: str = "\n    $ErrorActionPreference = 'Stop'\n    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n    $devices = @(\n        Get-CimInstance -ClassName Win32_VideoController |\n            Select-Object Name, DriverVersion, AdapterCompatibility\n    )\n    ConvertTo-Json -InputObject $devices -Depth 3 -Compress\n    "
    return parse_gpus_windows(
        run_json_command(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command])
    )


def parse_lspci_gpus(output: str) -> list[GpuDevice]:
    """Parse display-class PCI records; preserve vendor and device IDs in text."""
    devices: list[GpuDevice] = []
    for block in re.split("\\n\\s*\\n", output.strip()):
        if not block.strip():
            continue
        fields: dict[str, str] = {}
        for line in block.splitlines():
            tag, separator, value = line.partition(":")
            if not separator:
                raise FieldValueError(f"Malformed lspci line: {line!r}")
            if tag in {"Slot", "Class", "Vendor", "Device", "Driver"}:
                fields[tag] = value.strip()
        match: re.Match[str] | None = re.search("\\[([0-9a-fA-F]{4})\\]$", fields.get("Class", ""))
        if match is None:
            raise FieldValueError("Missing PCI class ID; expected lspci -nn output.")
        if not match.group(1).startswith("03"):
            continue
        slot: str = require_text(fields.get("Slot"), "PCI Slot")
        model: str = require_text(fields.get("Device"), "PCI Device")
        vendor: str | None = optional_text(fields.get("Vendor"), "PCI Vendor")
        name: str = model if vendor is None else f"{vendor} {model}"
        devices.append(
            make_device(
                "gpu",
                name=name,
                manufacturer=vendor,
                sources=["linux_lspci"],
                attributes={"driver_name": fields.get("Driver"), "pci_address": slot},
            )
        )
    return devices


def discover_gpus_linux() -> list[GpuDevice]:
    result: subprocess.CompletedProcess[str] = subprocess.run(
        ["lspci", "-vmm", "-nn", "-D", "-k"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=20,
    )
    return parse_lspci_gpus(result.stdout)


def parse_gpus_darwin(data: object) -> list[GpuDevice]:
    devices: list[GpuDevice] = []
    for record in records_from_json(data, section="SPDisplaysDataType"):
        raw_name: object = record.get("sppci_model")
        if raw_name is None:
            raw_name = record.get("_name")
        name: str | None = optional_text(raw_name, "GPU name")
        devices.append(make_device("gpu", name=name, sources=["darwin_system_profiler"]))
    return devices


def discover_gpus_darwin() -> list[GpuDevice]:
    return parse_gpus_darwin(
        run_json_command(["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"], timeout=60)
    )


def discover_gpus(operating_system: str | None = None) -> CollectionResult:
    system: str = platform.system() if operating_system is None else operating_system
    collectors: dict[str, Callable[[], Sequence[Device]]] = {
        "Windows": discover_gpus_windows,
        "Linux": discover_gpus_linux,
        "Darwin": discover_gpus_darwin,
    }
    return collect_devices(collectors.get(system), "gpu", system)
