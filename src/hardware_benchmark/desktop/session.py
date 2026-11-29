"""Durable desktop session files and final user-facing reports."""

import html
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict, cast
from uuid import uuid4

from ..storage import save_result_json

type Status = Literal["completed", "partial", "cancelled", "failed"]


class Outcome(TypedDict):
    status: Status
    message: str


def new_session(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / (datetime.now(UTC).strftime("%Y-%m-%d_%H%M%SZ_") + uuid4().hex[:8])
    path.mkdir(exist_ok=False)
    save_result_json(
        {
            "format": "desktop_session",
            "version": "1.0",
            "created_at": datetime.now(UTC).isoformat(),
            "preset": "rf-training-size-v1",
        },
        path / "session.json",
    )
    return path


def progress(path: Path, message: str) -> None:
    """One producer; atomic replacement prevents the GUI reading half a message."""
    temporary = path / "progress.tmp"
    temporary.write_text(json.dumps({"message": message}), encoding="utf-8")
    os.replace(temporary, path / "progress.json")


def read_message(path: Path) -> str:
    target = path / "progress.json"
    if not target.exists():
        return "Starting benchmark process…"
    with target.open("rb") as stream:
        raw = stream.read(8193)
    if len(raw) > 8192:
        raise ValueError("Progress record is too large")
    value: object = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError("Invalid progress record")
    message = cast(dict[str, object], value).get("message")
    if not isinstance(message, str):
        raise TypeError("Invalid progress message")
    return message


def read_outcome(path: Path) -> Outcome:
    with (path / "outcome.json").open("rb") as stream:
        raw = stream.read(8193)
    if len(raw) > 8192:
        raise ValueError("Outcome record is too large")
    value: object = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError("Invalid outcome record")
    fields = cast(dict[str, object], value)
    if (
        set(fields) != {"status", "message"}
        or fields["status"] not in ("completed", "partial", "cancelled", "failed")
        or not isinstance(fields["message"], str)
    ):
        raise ValueError("Invalid outcome fields")
    return cast(Outcome, fields)


def failure_reports(path: Path, status: Status, message: str) -> None:
    """Keep any original evidence. Missing final files become explicit failure records."""
    record: dict[str, object] = {
        "format": "desktop_failure",
        "version": "1.0",
        "status": status,
        "message": message,
        "measurements": None,
        "evidence_directory": "evidence",
    }
    if not (path / "benchmark_results.json").exists():
        save_result_json(record, path / "benchmark_results.json")
    if not (path / "report.md").exists():
        with (path / "report.md").open("x", encoding="utf-8") as stream:
            stream.write(
                f"# Benchmark {status}\n\n{message}\n\n"
                "No complete successful comparison is claimed. Any completed raw files remain in evidence/.\n"
            )
    if not (path / "report.html").exists():
        with (path / "report.html").open("x", encoding="utf-8") as stream:
            stream.write(
                '<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                "<title>Benchmark outcome</title><body><main>"
                f"<h1>Benchmark {html.escape(status)}</h1><p>{html.escape(message)}</p>"
                "<p>No complete successful comparison is claimed. Completed raw evidence is retained "
                "in the evidence folder. See worker.log and worker-details.log for diagnostic details.</p></main></body></html>"
            )


def finish(path: Path, status: Status, message: str) -> Outcome:
    outcome: Outcome = {"status": status, "message": message}
    save_result_json(outcome, path / "outcome.json")
    return outcome
