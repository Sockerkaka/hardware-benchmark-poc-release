"""Hardware discovery: memory."""

import platform

import psutil

from .commands import collect_devices
from .devices import make_device
from .models import CollectionResult, MemoryDevice
from .validation import optional_count


def read_memory_devices() -> list[MemoryDevice]:
    total: int | None = optional_count(psutil.virtual_memory().total, "system memory bytes")
    return [
        make_device(
            "memory",
            name="System memory",
            sources=["psutil.virtual_memory"],
            attributes={"memory_role": "system", "total_bytes": total},
        )
    ]


def discover_memory() -> CollectionResult:
    return collect_devices(read_memory_devices, "memory", platform.system())
