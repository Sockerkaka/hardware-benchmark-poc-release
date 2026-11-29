"""Pure RF evidence contracts shared by execution and offline reporting."""

import hashlib
from pathlib import Path
from typing import Literal, TypedDict, cast

from ..experiments.rf_profiles import RFResolvedPlan, RFTrialSlot, read_json, validate_plan
from .rf_validation import fixed, obj, require, validate_trial
from .validation import record, text, timestamp

type Status = Literal[
    "ok",
    "invalid_result",
    "error",
    "unavailable",
    "unsupported",
    "rejected",
    "cancelled",
    "interrupted",
    "not_run",
    "write_failed",
]


STATUSES = (
    "ok",
    "invalid_result",
    "error",
    "unavailable",
    "unsupported",
    "rejected",
    "cancelled",
    "interrupted",
    "not_run",
    "write_failed",
)


class Outcome(TypedDict):
    index: int
    attempt_id: str
    case_key: str
    status: Status
    phase: str
    reason: str | None
    report: str | None
    sha256: str | None


class TrialWire(TypedDict):
    format: Literal["rf_experiment_trial"]
    version: Literal["1.0"]
    session_id: str
    plan_sha256: str
    slot: dict[str, object]
    attempt_id: str
    status: Status
    phase: str
    reason: str | None
    legacy_measurement: dict[str, object] | None
    traceback: str | None


def digest_file(path: Path) -> str:
    require(not path.is_symlink(), str(path), "symlink evidence is not supported")
    with path.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    require(len(raw) <= 8 * 1024 * 1024, str(path), "evidence exceeds 8 MiB")
    return hashlib.sha256(raw).hexdigest()


def safe_read(folder: Path, name: str) -> object:
    path = folder / name
    require(
        not path.is_symlink() and path.resolve().parent == folder.resolve(), name, "unsafe file"
    )
    return read_json(path)


def read_session(folder: Path) -> tuple[RFResolvedPlan, dict[str, object], list[str]]:
    plan = validate_plan(safe_read(folder, "plan.json"))
    session = record(
        safe_read(folder, "session.json"),
        "session",
        {
            "format",
            "version",
            "session_id",
            "created_at",
            "plan_file_sha256",
            "host_label",
            "source_revision",
            "attempts",
        },
    )
    fixed(session["format"], "rf_experiment_session", "format")
    fixed(session["version"], "1.0", "version")
    fixed(session["plan_file_sha256"], digest_file(folder / "plan.json"), "plan_file_sha256")
    timestamp(session["created_at"], "created_at")
    for key in ("session_id", "host_label", "source_revision"):
        text(session[key], key, nonblank=True)
    attempts = session["attempts"]
    require(isinstance(attempts, list), "attempts", "expected array")
    ids = [text(item, "attempts", nonblank=True) for item in cast(list[object], attempts)]
    require(len(ids) == len(plan.slots) and len(set(ids)) == len(ids), "attempts", "invalid IDs")
    return plan, session, ids


def result_record(
    plan: RFResolvedPlan,
    session: dict[str, object],
    slot: RFTrialSlot,
    attempt: str,
    status: Status,
    phase: str,
    reason: str | None,
    measurement: dict[str, object] | None = None,
    trace: str | None = None,
) -> TrialWire:
    return {
        "format": "rf_experiment_trial",
        "version": "1.0",
        "session_id": text(session["session_id"], "session_id"),
        "plan_sha256": plan.semantic_sha256,
        "slot": slot.wire(),
        "attempt_id": attempt,
        "status": status,
        "phase": phase,
        "reason": reason,
        "legacy_measurement": measurement,
        "traceback": trace,
    }


def validate_result(
    value: object,
    plan: RFResolvedPlan,
    session: dict[str, object],
    slot: RFTrialSlot,
    attempt: str,
) -> TrialWire:
    data = record(value, "trial", set(result_record(plan, session, slot, attempt, "ok", "", None)))
    fixed(data["format"], "rf_experiment_trial", "format")
    fixed(data["version"], "1.0", "version")
    fixed(data["session_id"], session["session_id"], "session_id")
    fixed(data["plan_sha256"], plan.semantic_sha256, "plan_sha256")
    fixed(data["slot"], slot.wire(), "slot")
    fixed(data["attempt_id"], attempt, "attempt_id")
    require(data["status"] in STATUSES, "status", "unsupported status")
    text(data["phase"], "phase", nonblank=True)
    if data["status"] == "ok":
        fixed(data["reason"], None, "reason")
    else:
        text(data["reason"], "reason", nonblank=True)
    if data["traceback"] is not None:
        text(data["traceback"], "traceback", nonblank=True)
    measurement = data["legacy_measurement"]
    if measurement is not None:
        validate_trial(measurement)
        legacy = obj(measurement)
        fixed(legacy["comparison_id"], session["session_id"], "comparison_id")
        fixed(legacy["rows"], slot.rows, "rows")
        expected_status = "interrupted" if data["status"] == "cancelled" else data["status"]
        fixed(legacy["status"], expected_status, "measurement.status")
        fixed(legacy["phase"], data["phase"], "measurement.phase")
    else:
        require(data["status"] != "ok", "legacy_measurement", "success requires measurements")
    return cast(TrialWire, data)


def outcome(result: TrialWire, report: str | None = None, sha: str | None = None) -> Outcome:
    return {
        "index": cast(int, result["slot"]["index"]),
        "attempt_id": result["attempt_id"],
        "case_key": cast(str, result["slot"]["case_key"]),
        "status": result["status"],
        "phase": result["phase"],
        "reason": result["reason"],
        "report": report,
        "sha256": sha,
    }


def read_manifest(folder: Path, name: str = "manifest.json") -> dict[str, object]:
    plan, session, attempts = read_session(folder)
    data = record(
        safe_read(folder, name),
        "manifest",
        {"format", "version", "session_id", "finished_at", "outcomes"},
    )
    fixed(data["format"], "rf_experiment_manifest", "format")
    fixed(data["version"], "1.0", "version")
    fixed(data["session_id"], session["session_id"], "session_id")
    timestamp(data["finished_at"], "finished_at")
    raw = data["outcomes"]
    require(isinstance(raw, list), "outcomes", "expected array")
    entries = cast(list[object], raw)
    require(len(entries) == len(plan.slots), "outcomes", "one outcome required per slot")
    for entry, slot, attempt in zip(entries, plan.slots, attempts, strict=True):
        item = record(
            entry,
            "outcome",
            set(outcome(result_record(plan, session, slot, attempt, "ok", "complete", None))),
        )
        fixed(item["index"], slot.index, "index")
        fixed(item["case_key"], slot.case_key, "case_key")
        fixed(item["attempt_id"], attempt, "attempt_id")
        require(item["status"] in STATUSES, "status", "unknown status")
        text(item["phase"], "phase", nonblank=True)
        if item["status"] != "ok":
            text(item["reason"], "reason", nonblank=True)
        reference = item["report"]
        if reference is None:
            fixed(item["sha256"], None, "sha256")
            require(item["status"] != "ok", "report", "success requires evidence")
        else:
            require(
                reference in (f"trial-{slot.index}.json", f"recovered-{slot.index}.json"),
                "report",
                "unexpected reference",
            )
            reference = text(reference, "report")
            fixed(item["sha256"], digest_file(folder / reference), "sha256")
            result = validate_result(safe_read(folder, reference), plan, session, slot, attempt)
            fixed(
                item, dict(outcome(result, reference, digest_file(folder / reference))), "outcome"
            )
    return data
