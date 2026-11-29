"""Hardware discovery: validation."""

from collections.abc import Mapping
from typing import cast

from .models import CollectionStatus, DeviceType


class FieldTypeError(TypeError):
    """External data contains a value of an inappropriate type."""


class FieldValueError(ValueError):
    """External data is missing a required value or violates its constraints."""


def require_object(value: object, field_name: str) -> dict[str, object]:
    """Validate dictionary keys and expose unknown values as object, never Any."""
    if not isinstance(value, dict):
        raise FieldTypeError(f"{field_name} must be a dictionary.")
    raw_mapping = cast(Mapping[object, object], value)
    result: dict[str, object] = {}
    for key, item in raw_mapping.items():
        if not isinstance(key, str):
            raise FieldTypeError(f"{field_name} keys must be strings.")
        result[key] = item
    return result


def require_list(value: object, field_name: str) -> list[object]:
    if not isinstance(value, list):
        raise FieldTypeError(f"{field_name} must be a list.")
    return cast(list[object], value)


def require_text(value: object, field_name: str) -> str:
    if value is None:
        raise FieldValueError(f"{field_name} is required.")
    if not isinstance(value, str):
        raise FieldTypeError(f"{field_name} must be a string.")
    text: str = value.strip()
    if not text:
        raise FieldValueError(f"{field_name} must not be empty.")
    return text


def optional_text(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return require_text(value, field_name)


def optional_count(value: object, field_name: str = "count") -> int | None:
    """Accept unknown or a nonnegative integer; bool is not a hardware count."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise FieldTypeError(f"{field_name} must be an integer or None.")
    if value < 0:
        raise FieldValueError(f"{field_name} must not be negative.")
    return value


def optional_bool(value: object, field_name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise FieldTypeError(f"{field_name} must be a boolean or None.")
    return value


def require_device_type(value: object) -> DeviceType:
    text: str = require_text(value, "device_type")
    if text == "cpu":
        return "cpu"
    if text == "gpu":
        return "gpu"
    if text == "memory":
        return "memory"
    raise FieldValueError(f"Unsupported device type: {text}")


def require_status(value: object) -> CollectionStatus:
    text: str = require_text(value, "status")
    if text == "ok":
        return "ok"
    if text == "error":
        return "error"
    if text == "unsupported":
        return "unsupported"
    raise FieldValueError(f"Unknown collection status: {text}")


def require_keys(record: Mapping[str, object], expected: set[str], label: str) -> None:
    if set(record) != expected:
        raise FieldValueError(f"Unexpected {label} fields; expected {sorted(expected)}.")


def records_from_json(
    data: object, section: str | None = None, *, allow_single: bool = False
) -> list[dict[str, object]]:
    if section is not None:
        container: dict[str, object] = require_object(data, "JSON response")
        if section not in container:
            raise FieldValueError(f"Missing JSON section: {section}")
        data = container[section]
    if allow_single and isinstance(data, dict):
        # Discard the unknown generic dict arguments; require_object validates keys.
        return [require_object(cast(object, data), "record")]
    items: list[object] = require_list(data, "records")
    return [require_object(item, f"record[{index}]") for index, item in enumerate(items)]


def fallback_name(record: Mapping[str, object], primary: str, fallback: str) -> str:
    """Only absent/None primary values use the fallback; invalid values fail."""
    raw_name: object = record.get(primary)
    if raw_name is None:
        raw_name = record.get(fallback)
    return require_text(raw_name, f"{primary} or {fallback}")
