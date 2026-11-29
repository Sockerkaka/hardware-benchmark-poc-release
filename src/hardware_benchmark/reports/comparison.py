"""Bounded offline comparison import and deterministic JSON/Markdown summaries."""

import json
from pathlib import Path, PurePosixPath
from typing import Literal, TypedDict, cast

from ..benchmarks.cpu_baseline import BenchmarkConfig
from ..experiments.comparison_cases import (
    POLICY_ID,
    ComparisonCase,
    configuration,
    preflight,
)
from ..reporting import RequestedConfiguration, RunReport
from .markdown import escape_text, seconds, table
from .reader import (
    MAX_FILE_BYTES,
    check_json_depth,
    read_run_report,
    reject_constant,
    unique_object,
)
from .validation import ReportValidationError, enforce_value_limits, record, text, timestamp


class PlanCase(TypedDict):
    case_id: str
    requested_configuration: RequestedConfiguration
    resolved_configuration: RequestedConfiguration | None
    rejection_reason: str | None


class ComparisonPlan(TypedDict):
    format: Literal["cpu_size_comparison_plan"]
    version: Literal["1.0"]
    comparison_id: str
    policy_id: str
    provenance: Literal["native", "simulated"]
    host_label: str
    source_revision: str
    started_at: str
    cases: list[PlanCase]


class SavedOutcome(TypedDict):
    case_id: str
    status: Literal["ok", "error"]
    report: str
    run_id: str


class UnsavedOutcome(TypedDict):
    case_id: str
    status: Literal["rejected", "write_failed", "not_run"]
    reason: str


type CaseOutcome = SavedOutcome | UnsavedOutcome


class ComparisonManifest(TypedDict):
    format: Literal["cpu_size_comparison"]
    version: Literal["1.0"]
    comparison_id: str
    finished_at: str
    outcomes: list[CaseOutcome]


class ComparisonRow(TypedDict):
    case_id: str
    status: str
    reason: str | None
    group: int | None
    report: RunReport | None


class ComparisonSummary(TypedDict):
    format: Literal["cpu_size_comparison_summary"]
    version: Literal["1.0"]
    plan: ComparisonPlan
    manifest: ComparisonManifest
    rows: list[ComparisonRow]
    conditions: list[dict[str, object]]
    limitations: list[str]


def read_comparison_json(path: Path) -> object:
    """Reuse R1 decoding guards; never execute data from a saved comparison."""
    with path.open("rb") as source:
        raw = source.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("Comparison exceeds the 8 MiB import limit.")
    decoded = raw.decode("utf-8-sig")
    check_json_depth(decoded)
    value: object = json.loads(
        decoded, object_pairs_hook=unique_object, parse_constant=reject_constant
    )
    enforce_value_limits(value)
    return value


def array(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        raise ReportValidationError(path, "expected an array of three cases")
    items = cast(list[object], value)
    if len(items) != 3:
        raise ValueError(f"{path}: expected exactly three cases.")
    return items


def parse_configuration(value: object) -> BenchmarkConfig:
    fields = set(configuration(BenchmarkConfig()))
    values = record(value, "configuration", fields)
    integers: dict[str, int] = {}
    for key, item in values.items():
        if isinstance(item, bool) or not isinstance(item, int):
            raise ReportValidationError(f"configuration.{key}", "expected an integer")
        integers[key] = item
    return BenchmarkConfig(**integers)


def read_plan(path: Path) -> ComparisonPlan:
    value = read_comparison_json(path)
    plan = record(
        value,
        "plan",
        {
            "format",
            "version",
            "comparison_id",
            "policy_id",
            "provenance",
            "host_label",
            "source_revision",
            "started_at",
            "cases",
        },
    )
    if (plan["format"], plan["version"], plan["policy_id"]) != (
        "cpu_size_comparison_plan",
        "1.0",
        POLICY_ID,
    ):
        raise ValueError("Unsupported comparison plan/version/policy.")
    if plan["provenance"] not in ("native", "simulated"):
        raise ValueError("Unknown provenance.")
    for key in ("comparison_id", "host_label", "source_revision"):
        text(plan[key], key, nonblank=True)
    timestamp(plan["started_at"], "started_at")
    cases: list[ComparisonCase] = []
    entries: list[dict[str, object]] = []
    for item in array(plan["cases"], "cases"):
        entry = record(
            item,
            "case",
            {
                "case_id",
                "requested_configuration",
                "resolved_configuration",
                "rejection_reason",
            },
        )
        cases.append(
            ComparisonCase(
                text(entry["case_id"], "case_id", nonblank=True),
                parse_configuration(entry["requested_configuration"]),
            )
        )
        entries.append(entry)
    reasons = preflight(tuple(cases))
    for entry, case, reason in zip(entries, cases, reasons, strict=True):
        if entry["rejection_reason"] != reason:
            raise ValueError("Plan rejection reason disagrees with preflight.")
        resolved = entry["resolved_configuration"]
        if reason is None:
            if parse_configuration(resolved) != case.config:
                raise ValueError("Resolved configuration disagrees with request.")
        elif resolved is not None:
            raise ValueError("Rejected case cannot have a resolved configuration.")
    return cast(ComparisonPlan, value)  # Entire wire contract checked above.


def safe_report_path(directory: Path, reference: str) -> Path:
    """Require portable relative paths and contain resolved symlinks/junctions."""
    path = PurePosixPath(reference)
    if not reference or "\\" in reference or ":" in reference or path.is_absolute():
        raise ValueError("Unsafe report reference.")
    if any(part in ("", ".", "..") for part in reference.split("/")):
        raise ValueError("Unsafe report reference.")
    resolved = (directory / reference).resolve()
    if not resolved.is_relative_to(directory.resolve()):
        raise ValueError("Report reference escapes the comparison directory.")
    return resolved


def read_manifest(path: Path, plan: ComparisonPlan) -> ComparisonManifest:
    value = read_comparison_json(path)
    manifest = record(
        value,
        "manifest",
        {
            "format",
            "version",
            "comparison_id",
            "finished_at",
            "outcomes",
        },
    )
    if (manifest["format"], manifest["version"], manifest["comparison_id"]) != (
        "cpu_size_comparison",
        "1.0",
        plan["comparison_id"],
    ):
        raise ValueError("Manifest identity/version disagrees with plan.")
    timestamp(manifest["finished_at"], "finished_at")
    run_ids: set[str] = set()
    references: set[Path] = set()
    stopped = False
    for raw, case in zip(array(manifest["outcomes"], "outcomes"), plan["cases"], strict=True):
        if not isinstance(raw, dict):
            raise ReportValidationError("outcome", "expected an object")
        mapping = cast(dict[str, object], raw)
        status: object = mapping.get("status")
        saved = status in ("ok", "error")
        outcome = record(
            mapping,
            "outcome",
            {"case_id", "status"} | ({"report", "run_id"} if saved else {"reason"}),
        )
        if outcome["case_id"] != case["case_id"]:
            raise ValueError("Outcome case IDs/order disagree with plan.")
        if case["rejection_reason"] is not None:
            if status != "rejected" or outcome.get("reason") != case["rejection_reason"]:
                raise ValueError("Rejected plan case must retain its rejection.")
        elif status == "rejected":
            raise ValueError("Valid plan case cannot be rejected.")
        if saved:
            if stopped:
                raise ValueError("Executed case follows a stopped case.")
            run_id = text(outcome["run_id"], "run_id", nonblank=True)
            reference = text(outcome["report"], "report", nonblank=True)
            resolved = safe_report_path(path.parent, reference)
            if run_id in run_ids or resolved in references:
                raise ValueError("Duplicate run ID or report reference.")
            run_ids.add(run_id)
            references.add(resolved)
        else:
            if status not in ("rejected", "write_failed", "not_run"):
                raise ValueError("Unknown outcome status.")
            text(outcome["reason"], "reason", nonblank=True)
            if status in ("write_failed", "not_run"):
                if stopped and status == "write_failed":
                    raise ValueError("Write failure follows a stopped case.")
                stopped = True
    return cast(ComparisonManifest, value)  # Exact fields and relationships checked.


def conditions(report: RunReport) -> dict[str, object]:
    """Exclude timestamps, snapshot identity, and the deliberately varied input size."""
    request = report["requested_configuration"]
    return {
        "software": report["software"],
        "system": report["hardware"]["system"],
        "cpu_devices": [
            item for item in report["hardware"]["devices"] if item["device_type"] == "cpu"
        ],
        "fixed_configuration": {
            key: value for key, value in request.items() if key not in ("rows", "columns")
        },
        "workload": "numpy_cpu_sum_of_squares:1.0",
        "backend": "numpy",
        "dtype": "float64",
        "generator": "PCG64",
        "placement": "declared_cpu_known_backend",
    }


def summarize_comparison(directory: Path) -> ComparisonSummary:
    """Validate saved inputs; malformed reports remain visible but contribute no timings."""
    plan = read_plan(directory / "plan.json")
    manifest = read_manifest(directory / "manifest.json", plan)
    rows: list[ComparisonRow] = []
    groups: list[dict[str, object]] = []
    for case, outcome in zip(plan["cases"], manifest["outcomes"], strict=True):
        row: ComparisonRow = {
            "case_id": case["case_id"],
            "status": outcome["status"],
            "reason": None,
            "group": None,
            "report": None,
        }
        if outcome["status"] == "ok" or outcome["status"] == "error":
            try:
                report = read_run_report(safe_report_path(directory, outcome["report"]))
                if report["run_id"] != outcome["run_id"]:
                    raise ValueError("Run ID disagrees with manifest.")
                if report["requested_configuration"] != case["resolved_configuration"]:
                    raise ValueError("Report configuration disagrees with plan.")
                if report["benchmark"]["status"] != outcome["status"]:
                    raise ValueError("Report status disagrees with manifest.")
            except (OSError, ValueError) as error:
                row["status"] = "invalid_report"
                # No absolute paths/platform-dependent OSError prose in derived artifacts.
                row["reason"] = (
                    f"Report unavailable ({type(error).__name__})."
                    if isinstance(error, OSError)
                    else str(error).replace(str(directory.resolve()), "<comparison>")
                )
            else:
                observed = conditions(report)
                if observed not in groups:
                    groups.append(observed)
                row["group"] = groups.index(observed) + 1
                row["report"] = report
                row["reason"] = report["benchmark"]["error"]
                if row["group"] != 1:
                    differences = [key for key in observed if observed[key] != groups[0][key]]
                    detail = "Separate comparison group; differs from group 1: " + ", ".join(
                        differences
                    )
                    row["reason"] = detail + (f"; {row['reason']}" if row["reason"] else "")
        elif (
            outcome["status"] == "rejected"
            or outcome["status"] == "write_failed"
            or outcome["status"] == "not_run"
        ):
            row["reason"] = outcome["reason"]
        rows.append(row)
    return {
        "format": "cpu_size_comparison_summary",
        "version": "1.0",
        "plan": plan,
        "manifest": manifest,
        "rows": rows,
        "conditions": groups,
        "limitations": [
            "Numerical size experiment, not ML inference or a general CPU score.",
            "Serial ascending order; cache, scheduling, power and thermal conditions are uncontrolled.",
            "Five samples per case share one input; samples are not independent trials.",
            "Warmups are untimed; generation is separate; allocation is included in workload timing.",
            "Memory budgets estimate input plus temporary arrays, not peak process memory.",
            "No hard timeout, resume, accelerator verification or effective thread-count guarantee.",
            "Host label and source revision are operator declarations, not authenticated evidence.",
            "Reversed wall-clock timestamps may reflect clock adjustment; no duration is inferred from them.",
        ],
    }


def render_comparison(summary: ComparisonSummary) -> str:
    """Render validated derived data; no fresh timestamps or benchmark execution."""
    plan = summary["plan"]
    lines = [
        "# CPU size comparison",
        "",
        f"Host: {escape_text(plan['host_label'])}",
        "",
        f"Provenance: {escape_text(plan['provenance'])}; policy: {escape_text(plan['policy_id'])}",
        "",
        f"Comparison: {escape_text(plan['comparison_id'])}; source: {escape_text(plan['source_revision'])}",
        "",
        "Same NumPy CPU operation, three input sizes. Compare timings only within the same group.",
        "",
    ]
    cells: list[tuple[object, ...]] = []
    details: list[str] = []
    for case, row in zip(plan["cases"], summary["rows"], strict=True):
        config = case["requested_configuration"]
        result = row["report"]["benchmark"]["result"] if row["report"] is not None else None
        timing = result["workload"] if result is not None else None
        cells.append(
            (
                f"{config['rows']}×{config['columns']}",
                row["status"],
                row["group"],
                result["input_bytes"] if result is not None else "—",
                result["estimated_array_working_bytes"] if result is not None else "—",
                seconds(timing["median_seconds"]) if timing else "—",
                seconds(timing["mean_seconds"]) if timing else "—",
                seconds(timing["minimum_seconds"]) if timing else "—",
                seconds(timing["maximum_seconds"]) if timing else "—",
            )
        )
        details += [f"### {escape_text(case['case_id'])}", ""]
        if row["reason"]:
            details += [escape_text(row["reason"]), ""]
        if timing:
            details += [
                "Raw workload samples (seconds): "
                + ", ".join(f"{value:.17g}" for value in timing["samples_seconds"]),
                "",
            ]
        if row["report"] is not None:
            details += ["Warnings: " + escape_text("; ".join(row["report"]["warnings"])), ""]
    lines += table(
        (
            "Shape",
            "Outcome",
            "Group",
            "Input bytes",
            "Estimated array bytes",
            "Median",
            "Mean",
            "Min",
            "Max",
        ),
        cells,
    )
    lines += ["## Conditions and limits", "", *[f"- {item}" for item in summary["limitations"]], ""]
    for index, group in enumerate(summary["conditions"], 1):
        lines += [f"### Group {index}", ""]
        lines += table(
            ("Condition", "Recorded value"),
            (
                (key, json.dumps(value, sort_keys=True, ensure_ascii=False))
                for key, value in group.items()
            ),
        )
    lines += [
        "## Case details",
        "",
        *details,
        "Renderer version: 1. JSON and original run reports retain the full evidence.",
        "",
    ]
    return "\n".join(lines)
