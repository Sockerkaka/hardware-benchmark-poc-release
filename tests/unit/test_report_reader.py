"""File import limits, syntax, filesystem behavior, and source preservation."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from hardware_benchmark.reports.reader import MAX_FILE_BYTES, ReportReadError, read_run_report
from hardware_benchmark.reports.validation import ReportValidationError
from hardware_benchmark.storage import save_result_json
from tests.support.run_reports import change, saved_report


@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_reads_writer_output_and_preserves_source(tmp_path: Path, bom: bytes) -> None:
    path = tmp_path / "report.json"
    report = saved_report()
    save_result_json(report, path)
    original = bom + path.read_bytes()
    path.write_bytes(original)
    assert read_run_report(path) == report
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{",
        b"\xff",
        b'{"x":1,"x":2}',
        b'{"x":{"y":1,"y":2}}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":-Infinity}',
        b"\xef\xbb\xbf\xef\xbb\xbf{}",
        b"[" * 33 + b"]" * 33,
    ],
)
def test_invalid_encoding_and_json(tmp_path: Path, raw: bytes) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(raw)
    with pytest.raises(ReportReadError) as error:
        read_run_report(path)
    assert str(path) in str(error.value)
    assert path.read_bytes() == raw


def test_string_delimiters_do_not_count_as_nesting(tmp_path: Path) -> None:
    report = saved_report()
    report["warnings"] = ["[" * 40 + '\\"escaped]' * 40]
    path = tmp_path / "report.json"
    save_result_json(report, path)
    assert read_run_report(path) == report


def test_exponent_overflow_is_rejected(tmp_path: Path) -> None:
    report = saved_report()
    change(report, "benchmark.result.checksum", "EXPONENT_SENTINEL")
    text = json.dumps(report).replace('"EXPONENT_SENTINEL"', "1e999")
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ReportValidationError, match="checksum.*finite"):
        read_run_report(path)


@pytest.mark.parametrize("extra", [0, 1])
def test_file_byte_boundary(tmp_path: Path, extra: int) -> None:
    raw = json.dumps(saved_report()).encode("utf-8")
    path = tmp_path / "report.json"
    path.write_bytes(raw + b" " * (MAX_FILE_BYTES - len(raw) + extra))
    if extra:
        with pytest.raises(ReportReadError, match="bytes"):
            read_run_report(path)
    else:
        read_run_report(path)


def test_decoded_resource_limit_has_read_context(tmp_path: Path) -> None:
    report = saved_report()
    report["warnings"] = ["x" * 65_537]
    path = tmp_path / "report.json"
    save_result_json(report, path)
    with pytest.raises(ReportReadError, match="import limit"):
        read_run_report(path)


def test_native_filesystem_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_run_report(tmp_path / "missing.json")
    with patch.object(Path, "open", side_effect=PermissionError("denied")):
        with pytest.raises(PermissionError):
            read_run_report(tmp_path / "denied.json")
