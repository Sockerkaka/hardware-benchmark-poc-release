"""Hardware discovery: devices."""

from collections.abc import Mapping
from typing import Literal, overload

from .models import CpuDevice, CpuScope, Device, DeviceBase, DeviceType, GpuDevice, MemoryDevice
from .validation import (
    FieldValueError,
    optional_bool,
    optional_count,
    optional_text,
    require_device_type,
    require_keys,
    require_list,
    require_object,
    require_text,
)

ATTRIBUTE_KEYS: dict[DeviceType, set[str]] = {
    "cpu": {"scope", "physical_core_count", "logical_processor_count"},
    "gpu": {"integrated", "driver_name", "driver_version", "pci_address"},
    "memory": {"memory_role", "total_bytes"},
}


@overload
def make_device(
    device_type: Literal["cpu"],
    name: str | None,
    manufacturer: str | None = None,
    sources: list[str] | None = None,
    attributes: Mapping[str, object] | None = None,
) -> CpuDevice: ...


@overload
def make_device(
    device_type: Literal["gpu"],
    name: str | None,
    manufacturer: str | None = None,
    sources: list[str] | None = None,
    attributes: Mapping[str, object] | None = None,
) -> GpuDevice: ...


@overload
def make_device(
    device_type: Literal["memory"],
    name: str | None,
    manufacturer: str | None = None,
    sources: list[str] | None = None,
    attributes: Mapping[str, object] | None = None,
) -> MemoryDevice: ...


def make_device(
    device_type: DeviceType,
    name: str | None,
    manufacturer: str | None = None,
    sources: list[str] | None = None,
    attributes: Mapping[str, object] | None = None,
) -> Device:
    """Create a fresh, validated record; assembly later assigns its device ID."""
    category: DeviceType = require_device_type(device_type)
    supplied: dict[str, object] = {} if attributes is None else dict(attributes)
    unknown: set[str] = supplied.keys() - ATTRIBUTE_KEYS[category]
    if unknown:
        raise FieldValueError(f"Unknown {category} attributes: {sorted(unknown)}")
    source_values: list[object] = [] if sources is None else require_list(sources, "sources")
    base: DeviceBase = {
        "device_id": None,
        "name": optional_text(name, "name"),
        "manufacturer": optional_text(manufacturer, "manufacturer"),
        "sources": [require_text(source, "source") for source in source_values],
    }
    if category == "cpu":
        raw_scope: object = supplied.get("scope", "system_summary")
        scope_text: str = require_text(raw_scope, "CPU scope")
        if scope_text == "package":
            scope: CpuScope = "package"
        elif scope_text == "system_summary":
            scope = "system_summary"
        else:
            raise FieldValueError(f"Invalid CPU scope: {scope_text}")
        physical: int | None = optional_count(supplied.get("physical_core_count"))
        logical: int | None = optional_count(supplied.get("logical_processor_count"))
        if scope == "system_summary" and (physical is not None or logical is not None):
            raise FieldValueError("System-wide counts belong in the system record.")
        return {
            **base,
            "device_type": "cpu",
            "attributes": {
                "scope": scope,
                "physical_core_count": physical,
                "logical_processor_count": logical,
            },
        }
    if category == "gpu":
        return {
            **base,
            "device_type": "gpu",
            "attributes": {
                "integrated": optional_bool(supplied.get("integrated"), "integrated"),
                "driver_name": optional_text(supplied.get("driver_name"), "driver_name"),
                "driver_version": optional_text(supplied.get("driver_version"), "driver_version"),
                "pci_address": optional_text(supplied.get("pci_address"), "pci_address"),
            },
        }
    if supplied.get("memory_role", "system") != "system":
        raise FieldValueError("Only system memory pools are supported.")
    return {
        **base,
        "device_type": "memory",
        "attributes": {
            "memory_role": "system",
            "total_bytes": optional_count(supplied.get("total_bytes")),
        },
    }


def validate_device(value: object, *, require_id: bool = True) -> None:
    device: dict[str, object] = require_object(value, "device")
    require_keys(
        device,
        {"device_id", "device_type", "name", "manufacturer", "sources", "attributes"},
        "device",
    )
    if require_id:
        require_text(device["device_id"], "device_id")
    else:
        optional_text(device["device_id"], "device_id")
    category: DeviceType = require_device_type(device["device_type"])
    attributes: dict[str, object] = require_object(device["attributes"], "attributes")
    require_keys(attributes, ATTRIBUTE_KEYS[category], f"{category} attributes")
    name: str | None = optional_text(device["name"], "name")
    manufacturer: str | None = optional_text(device["manufacturer"], "manufacturer")
    sources: list[str] = [
        require_text(item, "source") for item in require_list(device["sources"], "sources")
    ]
    make_device(category, name, manufacturer, sources, attributes)
