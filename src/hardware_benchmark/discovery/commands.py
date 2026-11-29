"""Hardware discovery: commands."""

import json
import subprocess
from collections.abc import Callable, Mapping, Sequence

import psutil

from .devices import validate_device
from .models import CollectionResult, Device, DeviceType
from .validation import FieldTypeError, FieldValueError


def run_json_command(
    arguments: Sequence[str], timeout: float = 20, env: Mapping[str, str] | None = None
) -> object:
    """Run fixed arguments without a shell; decoded JSON still needs validation."""
    result: subprocess.CompletedProcess[str] = subprocess.run(
        arguments,
        capture_output=True,
        text=True,
        encoding="utf-8-sig",
        check=True,
        timeout=timeout,
        env=env,
    )
    decoded: object = json.loads(result.stdout)
    return decoded


def collect_devices(
    collector: Callable[[], Sequence[Device]] | None, category: DeviceType, operating_system: str
) -> CollectionResult:
    if collector is None:
        return {
            "status": "unsupported",
            "devices": [],
            "message": f"No {category} collector for {operating_system}",
        }
    try:
        devices: list[Device] = list(collector())
        for device in devices:
            validate_device(device, require_id=False)
            if device["device_type"] != category:
                raise FieldValueError("Collector category does not match device type.")
        return {"status": "ok", "devices": devices, "message": None}
    except (
        OSError,
        subprocess.SubprocessError,
        json.JSONDecodeError,
        FieldTypeError,
        FieldValueError,
        psutil.Error,
    ) as error:
        message: str = str(error)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            message = str(error.stderr).strip()
        return {"status": "error", "devices": [], "message": message}
