"""Offline RF experiment recovery, comparison groups and trial-level statistics."""

from pathlib import Path
from statistics import fmean, median, stdev
from typing import TypedDict, cast

from ..experiments.rf_profiles import RFResolvedPlan, RFTrialSlot, identity
from .rf_experiment_evidence import (
    STATUSES,
    digest_file,
    outcome,
    read_session,
    safe_read,
    validate_result,
)
from .rf_validation import dataset, fixed, items, obj, require, validate_context, validate_trial
from .validation import number, record, text, timestamp

ERRORS = (ValueError, TypeError, OSError, UnicodeError)
QUESTION = "How do training size and repeated fresh fits affect RF training time, prediction time and held-out quality?"
LIMITATIONS = [
    "Trials are independent executions with fixed data and model seeds, not independent datasets.",
    "Prediction calls within one fitted model are timing samples, not independent training trials.",
    "Only successful compatible trials enter aggregates; partial measurements remain visible separately.",
    "Sample standard deviation describes observed spread, not a confidence interval; it is unknown for n < 2.",
    "No overall score, ranking, statistical significance or automatic bottleneck diagnosis is inferred.",
    "Effective power, thermals, background load and thread counts may be unknown; recorded context is not proof of identical conditions.",
    "Training sizes use nested prefixes; held-out data is reused, never used for training.",
    "Serial round-major ordering is not randomized counterbalancing. No hard memory limit or deadline is enforced.",
]


class Statistics(TypedDict):
    observations: list[float]
    n: int
    mean: float | None
    median: float | None
    minimum: float | None
    maximum: float | None
    sample_sd: float | None


class TrialRow(TypedDict):
    index: int
    rows: int
    repetition: int
    case_key: str
    attempt_id: str
    status: str
    phase: str
    reason: str | None
    report: str | None
    sha256: str | None
    group: str | None
    included: bool
    warnings: list[str]
    measurement: dict[str, object] | None


class CaseSummary(TypedDict):
    group: str
    rows: int
    successful_trials: int
    requested_trials: int
    observation_indices: list[int]
    prediction_call_count: int
    training_seconds: Statistics
    prediction_trial_medians_seconds: Statistics
    accuracy: Statistics
    baseline_accuracy: Statistics
    accuracy_delta: Statistics


class Summary(TypedDict):
    format: str
    version: str
    renderer: str
    session_id: str
    question: str
    plan: dict[str, object]
    context: dict[str, object] | None
    datasets: dict[str, object] | None
    varied: list[str]
    limitations: list[str]
    warnings: list[str]
    trials: list[TrialRow]
    groups: list[dict[str, object]]
    cases: list[CaseSummary]
    coverage: dict[str, int]


def statistics(values: list[float]) -> Statistics:
    for value in values:
        number(value, "observation")
    result: Statistics = {
        "observations": values.copy(),
        "n": len(values),
        "mean": None,
        "median": None,
        "minimum": None,
        "maximum": None,
        "sample_sd": None,
    }
    if values:
        result.update(
            mean=fmean(values), median=median(values), minimum=min(values), maximum=max(values)
        )
    if len(values) > 1:
        result["sample_sd"] = stdev(values)
    for key in ("mean", "median", "minimum", "maximum", "sample_sd"):
        value = result[key]
        if value is not None:
            number(value, key)
    return result


def manifest_entries(
    folder: Path, session: dict[str, object], plan: RFResolvedPlan, attempts: list[str]
) -> list[dict[str, object]]:
    name = (
        "recovery-manifest.json"
        if (folder / "recovery-manifest.json").exists()
        else "manifest.json"
    )
    data = record(
        safe_read(folder, name),
        "manifest",
        {"format", "version", "session_id", "finished_at", "outcomes"},
    )
    fixed(data["format"], "rf_experiment_manifest", "format")
    fixed(data["version"], "1.0", "version")
    fixed(data["session_id"], session["session_id"], "session_id")
    timestamp(data["finished_at"], "finished_at")
    entries = [obj(value) for value in items(data["outcomes"])]
    require(len(entries) == len(plan.slots), "outcomes", "one outcome per planned slot required")
    for entry, slot, attempt in zip(entries, plan.slots, attempts, strict=True):
        record(
            entry,
            "outcome",
            {"index", "attempt_id", "case_key", "status", "phase", "reason", "report", "sha256"},
        )
        fixed(entry["index"], slot.index, "index")
        fixed(entry["attempt_id"], attempt, "attempt_id")
        fixed(entry["case_key"], slot.case_key, "case_key")
        require(entry["status"] in STATUSES, "status", "unsupported status")
        text(entry["phase"], "phase", nonblank=True)
        if entry["status"] == "ok":
            fixed(entry["reason"], None, "reason")
            require(entry["report"] is not None, "report", "successful outcome requires evidence")
        else:
            text(entry["reason"], "reason", nonblank=True)
        if entry["report"] is None:
            fixed(entry["sha256"], None, "sha256")
    return entries


def read_datasets(folder: Path, plan: RFResolvedPlan) -> dict[str, object]:
    data = record(
        safe_read(folder, "datasets.json"),
        "datasets",
        {"generation_seconds", "training", "evaluation"},
    )
    number(data["generation_seconds"], "generation_seconds", nonnegative=True)
    training = record(data["training"], "training", {str(s.rows) for s in plan.slots})
    for size, description in training.items():
        dataset(description, int(size), 42)
    dataset(data["evaluation"], 2048, 43)
    return data


def partial_checkpoint(
    folder: Path, slot: RFTrialSlot, session: dict[str, object]
) -> dict[str, object] | None:
    latest = None
    for index in range(1, 17):
        path = folder / f"checkpoint-{slot.index}-{index}.json"
        if not path.exists():
            break
        try:
            raw = obj(safe_read(folder, path.name))
            checked = dict(raw)
            # Validation-only bound for an unfinished record; do not emit an invented timestamp.
            checked.update(
                status="interrupted",
                reason="Uncommitted checkpoint",
                finished_at=raw["finished_at"] or raw["started_at"],
            )
            validate_trial(checked)
            fixed(checked["comparison_id"], session["session_id"], "comparison_id")
            fixed(checked["rows"], slot.rows, "rows")
            latest = raw
        except ERRORS:
            break
    return latest


def load_row(
    folder: Path,
    plan: RFResolvedPlan,
    session: dict[str, object],
    slot: RFTrialSlot,
    attempt: str,
    entry: dict[str, object] | None,
) -> TrialRow:
    row: TrialRow = {
        "index": slot.index,
        "rows": slot.rows,
        "repetition": slot.repetition,
        "case_key": slot.case_key,
        "attempt_id": attempt,
        "status": "not_run",
        "phase": "pending",
        "reason": "No terminal evidence; execution of this slot is not established",
        "report": None,
        "sha256": None,
        "group": None,
        "included": False,
        "warnings": [],
        "measurement": None,
    }
    try:
        if entry is not None:
            row.update(
                status=text(entry["status"], "status"),
                phase=text(entry["phase"], "phase"),
                reason=cast(str | None, entry["reason"]),
            )
            reference = entry["report"]
        elif (folder / f"trial-{slot.index}.json.commit").exists():
            reference = f"trial-{slot.index}.json"
            commit = record(safe_read(folder, f"{reference}.commit"), "commit", {"sha256"})
            entry = {"sha256": commit["sha256"]}
        else:
            reference = None
        if reference is not None:
            require(
                reference in (f"trial-{slot.index}.json", f"recovered-{slot.index}.json"),
                "report",
                "unsafe or wrong-slot reference",
            )
            reference = text(reference, "report")
            sha = digest_file(folder / reference)
            require(entry is not None, "outcome", "missing digest")
            if entry is None:
                raise ValueError("Missing outcome")
            fixed(sha, entry["sha256"], "sha256")
            result = validate_result(safe_read(folder, reference), plan, session, slot, attempt)
            if "status" in entry:
                fixed(entry, dict(outcome(result, reference, sha)), "outcome")
            row.update(
                status=result["status"],
                phase=result["phase"],
                reason=result["reason"],
                report=reference,
                sha256=sha,
                measurement=result["legacy_measurement"],
            )
        elif (folder / f"start-{slot.index}.json").exists():
            row["measurement"] = partial_checkpoint(folder, slot, session)
            if entry is None:
                row.update(
                    status="interrupted",
                    phase="incomplete",
                    reason="Started attempt has no committed terminal result",
                )
            row["warnings"].append(
                "Recovered checkpoint only; excluded from successful aggregates."
            )
        if row["measurement"] is not None:
            row["warnings"].extend(
                text(v, "warning") for v in items(row["measurement"]["warnings"])
            )
    except ERRORS as error:
        row.update(status="invalid_report", phase="import", reason=str(error), measurement=None)
    return row


def timing(measurement: dict[str, object], stage: str) -> dict[str, object]:
    return obj(obj(measurement["stages"])[stage])


def summarize(folder: Path) -> Summary:
    plan, session, attempts = read_session(folder)
    warnings: list[str] = []
    entries = None
    try:
        entries = manifest_entries(folder, session, plan, attempts)
    except ERRORS as error:
        warnings.append(f"Manifest unavailable/invalid; recovered committed trials only: {error}")
    context = None
    datasets = None
    try:
        context = obj(safe_read(folder, "context.json"))
        validate_context(context)
    except ERRORS as error:
        context = None
        warnings.append(f"Session context unavailable/invalid: {error}")
    try:
        datasets = read_datasets(folder, plan)
    except ERRORS as error:
        warnings.append(f"Dataset preparation evidence unavailable/invalid: {error}")
    rows = [
        load_row(folder, plan, session, slot, attempt, entries[i] if entries is not None else None)
        for i, (slot, attempt) in enumerate(zip(plan.slots, attempts, strict=True))
    ]
    groups: list[dict[str, object]] = []
    group_keys: list[dict[str, object]] = []
    for row in rows:
        measurement = row["measurement"]
        if row["status"] != "ok" or measurement is None:
            continue
        try:
            require(
                datasets is not None, "datasets", "cannot verify successful trial input identities"
            )
            if datasets is None:
                raise ValueError("Dataset identities unavailable")
            fixed(
                measurement["training"],
                obj(datasets["training"])[str(row["rows"])],
                "training identity",
            )
            fixed(measurement["evaluation"], datasets["evaluation"], "evaluation identity")
            observed = dict(obj(measurement["context"]))
            # Labels describe a record; hardware/runtime/source/recipe/provenance define comparison.
            observed.pop("host_label")
            key = {
                "context": observed,
                "evaluation": measurement["evaluation"],
                "parameters": measurement["parameters"],
                "policy": plan.profile.wire()["fixed_recipe"],
            }
            if key not in group_keys:
                group_keys.append(key)
                groups.append(
                    {
                        "id": identity(key),
                        "conditions": key,
                        "reason": "Same recorded fixed conditions"
                        if len(groups) == 0
                        else "Recorded hardware/runtime/source or fixed conditions differ; kept separate",
                    }
                )
            row["group"] = str(groups[group_keys.index(key)]["id"])
            row["included"] = True
            if context is None or measurement["context"] != context:
                row["warnings"].append(
                    "Trial context differs from or lacks the session context; grouping uses the recorded trial context."
                )
        except ERRORS as error:
            row.update(
                status="invalid_report", phase="identity", reason=str(error), measurement=None
            )
    cases: list[CaseSummary] = []
    for group in groups:
        for size in sorted({s.rows for s in plan.slots}):
            selected = [
                row
                for row in rows
                if row["included"] and row["group"] == group["id"] and row["rows"] == size
            ]
            if not selected:
                continue
            measurements = [
                row["measurement"] for row in selected if row["measurement"] is not None
            ]
            cases.append(
                {
                    "group": str(group["id"]),
                    "rows": size,
                    "successful_trials": len(selected),
                    "requested_trials": plan.profile.wire()["trials_per_size"],
                    "observation_indices": [row["index"] for row in selected],
                    "prediction_call_count": len(selected) * 5,
                    "training_seconds": statistics(
                        [
                            number(timing(m, "training")["median_seconds"], "fit")
                            for m in measurements
                        ]
                    ),
                    "prediction_trial_medians_seconds": statistics(
                        [
                            number(timing(m, "prediction")["median_seconds"], "prediction")
                            for m in measurements
                        ]
                    ),
                    "accuracy": statistics(
                        [number(obj(m["quality"])["accuracy"], "accuracy") for m in measurements]
                    ),
                    "baseline_accuracy": statistics(
                        [
                            number(obj(m["quality"])["baseline_accuracy"], "baseline")
                            for m in measurements
                        ]
                    ),
                    "accuracy_delta": statistics(
                        [number(obj(m["quality"])["accuracy_delta"], "delta") for m in measurements]
                    ),
                }
            )
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    return {
        "format": "rf_experiment_summary",
        "version": "1.0",
        "renderer": "rf-experiment-report-1.0",
        "session_id": text(session["session_id"], "session_id"),
        "question": QUESTION,
        "plan": plan.wire(),
        "context": context,
        "datasets": datasets,
        "varied": (
            (
                ["Training rows (nested prefixes)"]
                if len({slot.rows for slot in plan.slots}) > 1
                else []
            )
            + (
                ["Independent fresh-fit repetition"]
                if plan.profile.wire()["trials_per_size"] > 1
                else []
            )
        ),
        "limitations": LIMITATIONS.copy(),
        "warnings": warnings,
        "trials": rows,
        "groups": groups,
        "cases": cases,
        "coverage": counts,
    }
