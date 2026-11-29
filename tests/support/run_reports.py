"""Saved report fixtures; native and simulated provenance lives beside the JSON."""

import json
from pathlib import Path
from typing import cast

FIXTURES = Path(__file__).resolve().parents[1] / "data" / "reports"


def saved_report(name: str = "native_success") -> dict[str, object]:
    value: object = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return cast(dict[str, object], value)


def change(report: dict[str, object], path: str, value: object) -> None:
    parts = path.split(".")
    current = report
    for part in parts[:-1]:
        child = current[part]
        assert isinstance(child, dict)
        current = cast(dict[str, object], child)
    current[parts[-1]] = value
