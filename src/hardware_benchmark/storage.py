"""Strict JSON persistence for reports. Existing result files are preserved."""

import json
from collections.abc import Mapping
from pathlib import Path


def save_result_json(result: Mapping[str, object], output_path: Path) -> None:
    """Validate serialization before writing; fail rather than overwrite a result."""
    serialized: str = json.dumps(dict(result), indent=2, ensure_ascii=False, allow_nan=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(serialized + "\n")
