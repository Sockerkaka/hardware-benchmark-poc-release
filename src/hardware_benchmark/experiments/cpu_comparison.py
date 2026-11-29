"""Serial execution of the fixed CPU comparison with immutable artifacts."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from ..reporting import collect_run
from ..reports.comparison import (
    CaseOutcome,
    ComparisonManifest,
    ComparisonPlan,
    PlanCase,
    render_comparison,
    summarize_comparison,
)
from ..reports.validation import validate_run_report
from ..storage import save_result_json
from .comparison_cases import POLICY_ID, ComparisonCase, comparison_cases, configuration, preflight


def save_summary(directory: Path, output_directory: Path) -> bool:
    """Rebuild saved evidence; require a fresh output directory to avoid mixed exports."""
    summary = summarize_comparison(directory)
    markdown = render_comparison(summary)
    output_directory.mkdir(parents=True, exist_ok=False)
    save_result_json(summary, output_directory / "summary.json")
    with (output_directory / "summary.md").open("x", encoding="utf-8", newline="\n") as output:
        output.write(markdown)
    return all(row["status"] == "ok" for row in summary["rows"])


def run_comparison(
    output_root: Path,
    host_label: str,
    source_revision: str = "unknown",
    *,
    provenance: Literal["native", "simulated"] = "native",
    cases: tuple[ComparisonCase, ...] | None = None,
) -> tuple[Path, bool]:
    """Preflight all requests, save the plan, execute serially, then derive summaries.

    Expected persistence failures stop later work. A keyboard interrupt retains a
    final manifest where possible. Other programming errors surface; the plan and
    any completed reports remain on disk. No resume or crash-atomicity is promised.
    """
    if not host_label.strip() or not source_revision.strip():
        raise ValueError("Host label and source revision must be nonblank.")
    if provenance not in ("native", "simulated"):
        raise ValueError("Unknown provenance.")
    selected = comparison_cases() if cases is None else cases
    reasons = preflight(selected)
    comparison_id = str(uuid4())
    directory = output_root / f"cpu-comparison-{comparison_id}"
    entries: list[PlanCase] = [
        {
            "case_id": case.case_id,
            "requested_configuration": configuration(case.config),
            "resolved_configuration": configuration(case.config) if reason is None else None,
            "rejection_reason": reason,
        }
        for case, reason in zip(selected, reasons, strict=True)
    ]
    plan: ComparisonPlan = {
        "format": "cpu_size_comparison_plan",
        "version": "1.0",
        "comparison_id": comparison_id,
        "policy_id": POLICY_ID,
        "provenance": provenance,
        "host_label": host_label,
        "source_revision": source_revision,
        "started_at": datetime.now(UTC).isoformat(),
        "cases": entries,
    }
    directory.mkdir(parents=True, exist_ok=False)
    save_result_json(plan, directory / "plan.json")
    outcomes: list[CaseOutcome] = [
        {"case_id": case.case_id, "status": "rejected", "reason": reason}
        if reason is not None
        else {"case_id": case.case_id, "status": "not_run", "reason": "Execution not reached."}
        for case, reason in zip(selected, reasons, strict=True)
    ]
    seen_run_ids: set[str] = set()
    for index, (case, reason) in enumerate(zip(selected, reasons, strict=True)):
        if reason is not None:
            continue
        try:
            report = validate_run_report(collect_run(case.config))
            if report["requested_configuration"] != configuration(case.config):
                raise ValueError("Producer returned a different configuration.")
            if report["run_id"] in seen_run_ids:
                raise ValueError("Producer returned a duplicate run ID.")
            seen_run_ids.add(report["run_id"])
            reference = f"runs/case-{index + 1}.json"
            try:
                save_result_json(report, directory / reference)
            except OSError as error:
                outcomes[index] = {
                    "case_id": case.case_id,
                    "status": "write_failed",
                    "reason": f"Report persistence failed: {type(error).__name__}: {error}",
                }
                break
            outcomes[index] = {
                "case_id": case.case_id,
                "status": report["benchmark"]["status"],
                "report": reference,
                "run_id": report["run_id"],
            }
        except KeyboardInterrupt:
            outcomes[index] = {
                "case_id": case.case_id,
                "status": "not_run",
                "reason": "Interrupted; no authoritative completed report recorded. Inspect retained files.",
            }
            break
    manifest: ComparisonManifest = {
        "format": "cpu_size_comparison",
        "version": "1.0",
        "comparison_id": comparison_id,
        "finished_at": datetime.now(UTC).isoformat(),
        "outcomes": outcomes,
    }
    save_result_json(manifest, directory / "manifest.json")
    succeeded = save_summary(directory, directory / "summary")
    return directory, succeeded
