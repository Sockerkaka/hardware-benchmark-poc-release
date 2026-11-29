"""Bounded UTF-8 JSON import; no discovery, execution, or source modification."""

import json
from pathlib import Path

from ..reporting import RunReport
from .validation import MAX_DEPTH, ReportLimitError, validate_run_report

MAX_FILE_BYTES = 8 * 1024 * 1024


class ReportReadError(ValueError):
    """A report could not be decoded within the import policy."""


def check_json_depth(source: str) -> None:
    depth = 0
    in_string = False
    escaped = False
    for character in source:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
        elif character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                raise ReportReadError(f"nesting exceeds {MAX_DEPTH}")
        elif character in "]}":
            depth -= 1


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ReportReadError(f"duplicate object key: {key!r}")
        result[key] = value
    return result


def reject_constant(value: str) -> object:
    raise ReportReadError(f"non-finite JSON constant: {value}")


def read_run_report(path: Path) -> RunReport:
    """Read schema 1.0; preserve native filesystem errors and schema field paths."""
    with path.open("rb") as source:
        raw = source.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ReportReadError(f"{path}: import limit: exceeds {MAX_FILE_BYTES} bytes")
    try:
        decoded = raw.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as error:
        raise ReportReadError(f"{path}: UTF-8 decoding: {error}") from error
    try:
        check_json_depth(decoded)
        value: object = json.loads(
            decoded, object_pairs_hook=unique_object, parse_constant=reject_constant
        )
    except (ValueError, RecursionError) as error:
        raise ReportReadError(f"{path}: JSON decoding: {error}") from error
    try:
        return validate_run_report(value)
    except ReportLimitError as error:
        raise ReportReadError(f"{path}: import limit: {error}") from error
