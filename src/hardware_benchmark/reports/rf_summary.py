"""Rebuild RF summaries from bounded saved JSON, without fitting or discovery."""

import hashlib
from pathlib import Path

from ..storage import save_result_json
from .comparison import read_comparison_json, safe_report_path
from .markdown import escape_text
from .reader import MAX_FILE_BYTES
from .rf_validation import (
    fixed,
    items,
    obj,
    require,
    text,
    validate_manifest,
    validate_plan,
    validate_trial,
)


def file_digest(path: Path) -> str:
    with path.open("rb") as source:
        raw = source.read(MAX_FILE_BYTES + 1)
    require(len(raw) <= MAX_FILE_BYTES, "file", "exceeds import limit")
    return hashlib.sha256(raw).hexdigest()


def summarize(directory: Path) -> dict[str, object]:
    plan = validate_plan(read_comparison_json(directory / "plan.json"))
    manifest = validate_manifest(read_comparison_json(directory / "manifest.json"), plan)
    rows: list[dict[str, object]] = []
    groups: list[dict[str, object]] = []
    for raw in items(manifest["outcomes"]):
        outcome = obj(raw)
        row: dict[str, object] = {
            "case_id": outcome["case_id"],
            "status": outcome["status"],
            "reason": outcome["reason"],
            "report": outcome["report"],
            "group": None,
            "stages": None,
            "quality": None,
            "warnings": [],
        }
        if outcome["report"] is not None:
            try:
                path = safe_report_path(directory, text(outcome["report"], "report"))
                fixed(file_digest(path), outcome["sha256"], "sha256")
                trial = validate_trial(read_comparison_json(path))
                for key in ("case_id", "trial_id", "status", "reason"):
                    fixed(trial[key], outcome[key], key)
                fixed(trial["comparison_id"], plan["comparison_id"], "comparison_id")
                fixed(obj(trial["context"])["recipe"], obj(plan["context"])["recipe"], "recipe")
                row["warnings"] = trial["warnings"]
                # Keep completed phases of failures visible; never assign them a successful group.
                row["stages"] = trial["stages"]
                if trial["status"] == "ok":
                    key = {
                        "context": trial["context"],
                        "evaluation": trial["evaluation"],
                        "parameters": trial["parameters"],
                    }
                    if key not in groups:
                        if groups:
                            row["reason"] = (
                                "Held-fixed conditions differ; kept in a separate group."
                            )
                        groups.append(key)
                    row["group"] = groups.index(key) + 1
                    row["quality"] = trial["quality"]
                    if trial["context"] != plan["context"]:
                        row["reason"] = (
                            "Held-fixed context differs from the saved plan; separate group."
                        )
            except (ValueError, TypeError, OSError, UnicodeError) as error:
                row.update(
                    status="malformed", reason=str(error), stages=None, quality=None, group=None
                )
        rows.append(row)
    return {
        "format": "rf_training_summary",
        "version": "1.0",
        "renderer": "rf-markdown-1.0",
        "comparison_id": plan["comparison_id"],
        "context": plan["context"],
        "generation_seconds": manifest["generation_seconds"],
        "groups": groups,
        "cases": rows,
    }


def render(summary: dict[str, object]) -> str:
    context = obj(summary["context"])
    lines = [
        "# Random-forest training comparison",
        "",
        f"Host: {escape_text(str(context['host_label']))}",
        "",
        f"Comparison: {escape_text(str(summary['comparison_id']))}",
        "",
        "Training rows vary; 16 features and 2,048 held-out evaluation rows stay fixed.",
        "Each case fits a fresh 32-tree forest (maximum depth 8, requested n_jobs=1).",
        "One fit sample is one trial; five prediction samples reuse that fitted model.",
        "",
        "| Case | Status | Group | Fit seconds | Prediction median seconds | Accuracy | Baseline | Delta |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for raw in items(summary["cases"]):
        row = obj(raw)
        stages = obj(row["stages"]) if row["stages"] is not None else {}
        fit = obj(stages["training"])["mean_seconds"] if "training" in stages else None
        prediction = obj(stages["prediction"])["median_seconds"] if "prediction" in stages else None
        quality = obj(row["quality"]) if row["quality"] is not None else {}
        values = [
            row["case_id"],
            row["status"],
            row["group"],
            fit,
            prediction,
            quality.get("accuracy"),
            quality.get("baseline_accuracy"),
            quality.get("accuracy_delta"),
        ]
        lines.append(
            "| "
            + " | ".join("—" if value is None else escape_text(str(value)) for value in values)
            + " |"
        )
    lines.extend(["", "## Case evidence", ""])
    for raw in items(summary["cases"]):
        row = obj(raw)
        lines.extend(
            [
                f"### {escape_text(str(row['case_id']))}",
                "",
                f"Saved report: {escape_text(str(row['report']))}",
                "",
            ]
        )
        if row["reason"] is not None:
            lines.extend([escape_text(str(row["reason"])), ""])
        for warning in items(row["warnings"]):
            lines.extend([escape_text(str(warning)), ""])
        if row["stages"] is not None:
            for phase, timing in obj(row["stages"]).items():
                stats = obj(timing)
                lines.append(
                    f"- {phase}: samples (seconds) {stats['samples_seconds']}; "
                    f"mean {stats['mean_seconds']}; median {stats['median_seconds']}."
                )
            lines.append("")
    lines.extend(
        [
            "## Interpretation and limits",
            "",
            f"Session generation seconds: {summary['generation_seconds']} (once, shared across cases).",
            "Preparation copies training arrays. Initialization constructs an unfitted estimator.",
            "Training includes fit's internal conversion/allocation. Prediction includes output allocation;",
            "warmup and output checks are excluded. Evaluation computes metrics without another prediction.",
            "Full recipe, seeds, digests, runtime/thread context and model structure are in the JSON evidence.",
            "Groups require matching held-fixed conditions; different groups must not be pooled.",
            "Synthetic accuracy is not real-world quality. Low-quality valid outcomes remain visible.",
            "Fixed ascending order may include order/cache effects. No monotonic trend or speed ranking is assumed.",
            "The 16 MiB managed-array budget excludes model/runtime memory; there is no hard timeout.",
            "n_jobs=1 does not guarantee one process thread. No GPU, cold-cache or RAM-reclamation claim.",
            "",
        ]
    )
    return "\n".join(lines)


def export_summary(directory: Path, output: Path, *, create: bool = True) -> dict[str, object]:
    summary = summarize(directory)
    if create:
        output.mkdir(parents=True, exist_ok=False)
    save_result_json(summary, output / "summary.json")
    with (output / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render(summary))
    return summary
