"""RF uses the bounded R1 decoder, never executable model deserialization."""

from pathlib import Path

import pytest

from hardware_benchmark.reports.comparison import read_comparison_json, safe_report_path
from hardware_benchmark.reports.reader import MAX_FILE_BYTES
from hardware_benchmark.reports.rf_validation import validate_trial
from hardware_benchmark.storage import save_result_json
from tests.support.random_forest import trial


@pytest.mark.parametrize(
    "raw",
    [
        b'{"a":1,"a":2}',
        b'{"a":NaN}',
        b'{"a":Infinity}',
        b"[" * 33 + b"0" + b"]" * 33,
        b"\xff",
        b"{}" + b" " * MAX_FILE_BYTES,
    ],
    ids=["duplicate-key", "nan", "infinity", "depth-limit", "invalid-utf8", "byte-limit"],
)
def test_bounded_decoding(tmp_path: Path, raw: bytes) -> None:
    source = tmp_path / "trial.json"
    source.write_bytes(raw)
    with pytest.raises((ValueError, UnicodeError)):
        read_comparison_json(source)
    assert source.read_bytes() == raw


@pytest.mark.parametrize(
    "reference",
    ["../outside.json", "/outside.json", "C:/outside.json", "a\\b.json", "a//b.json", "./b.json"],
)
def test_unsafe_references(tmp_path: Path, reference: str) -> None:
    with pytest.raises(ValueError):
        safe_report_path(tmp_path, reference)


def test_trial_roundtrip(tmp_path: Path) -> None:
    report = trial()
    path = tmp_path / "trial.json"
    save_result_json(report, path)
    before = path.read_bytes()
    assert validate_trial(read_comparison_json(path)) == report
    assert path.read_bytes() == before
