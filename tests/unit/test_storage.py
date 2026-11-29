"""JSON output is finite, readable, and never overwrites an existing run."""

import json
from pathlib import Path

import pytest

from hardware_benchmark.storage import save_result_json


def test_storage_creates_parent_and_preserves_unicode(tmp_path: Path) -> None:
    path: Path = tmp_path / "nested/result.json"
    payload: dict[str, object] = {"name": "Test åäö", "values": [1, 2]}
    save_result_json(payload, path)
    assert json.loads(path.read_text(encoding="utf-8")) == payload


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), object()])
def test_invalid_serialization_creates_no_file(tmp_path: Path, bad_value: object) -> None:
    path: Path = tmp_path / "result.json"
    with pytest.raises((ValueError, TypeError)):
        save_result_json({"value": bad_value}, path)
    assert not path.exists()


def test_existing_result_is_not_overwritten(tmp_path: Path) -> None:
    path: Path = tmp_path / "result.json"
    path.write_text("original", encoding="utf-8")
    with pytest.raises(FileExistsError):
        save_result_json({"value": 1}, path)
    assert path.read_text(encoding="utf-8") == "original"
