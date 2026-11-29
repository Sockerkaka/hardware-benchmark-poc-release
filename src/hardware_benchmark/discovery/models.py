"""Hardware discovery: models."""

from typing import Literal, TypedDict

type DeviceType = Literal["cpu", "gpu", "memory"]

type CollectionStatus = Literal["ok", "error", "unsupported"]

type CpuScope = Literal["package", "system_summary"]


class CpuAttributes(TypedDict):
    scope: CpuScope
    physical_core_count: int | None
    logical_processor_count: int | None


class GpuAttributes(TypedDict):
    integrated: bool | None
    driver_name: str | None
    driver_version: str | None
    pci_address: str | None


class MemoryAttributes(TypedDict):
    memory_role: Literal["system"]
    total_bytes: int | None


class DeviceBase(TypedDict):
    device_id: str | None
    name: str | None
    manufacturer: str | None
    sources: list[str]


class CpuDevice(DeviceBase):
    device_type: Literal["cpu"]
    attributes: CpuAttributes


class GpuDevice(DeviceBase):
    device_type: Literal["gpu"]
    attributes: GpuAttributes


class MemoryDevice(DeviceBase):
    device_type: Literal["memory"]
    attributes: MemoryAttributes


type Device = CpuDevice | GpuDevice | MemoryDevice


class CollectionSummary(TypedDict):
    status: CollectionStatus
    message: str | None


class CollectionResult(CollectionSummary):
    devices: list[Device]


class SystemInfo(TypedDict):
    operating_system: str
    os_release: str
    architecture: str
    python_version: str
    physical_cpu_core_count: int | None
    logical_cpu_count: int | None


class HardwareReport(TypedDict):
    schema_version: Literal["0.1"]
    collected_at: str
    system: SystemInfo
    devices: list[Device]
    collection_results: dict[DeviceType, CollectionSummary]
