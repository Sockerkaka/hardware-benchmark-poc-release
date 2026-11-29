"""Child-process adapter: progress, cooperative cancellation and all three report formats."""

import json
import platform
import traceback
from pathlib import Path

from .. import __version__
from ..experiments.rf_comparison import compare
from ..presentation.rf_html import export_html
from ..reports.rf_summary import render
from ..reports.rf_validation import items, obj
from ..storage import save_result_json
from .session import failure_reports, finish, progress

LABELS = {
    "runtime": "Checking the bundled ML runtime",
    "discovery": "Discovering hardware",
    "generation": "Preparing reproducible data",
    "preparation": "Copying training data",
    "initialization": "Creating a fresh forest",
    "training": "Training the forest",
    "warmup": "Warming up prediction",
    "prediction": "Measuring prediction",
    "evaluation": "Evaluating accuracy",
    "saving": "Saving benchmark evidence",
}


def source_revision() -> str:
    info = Path(__file__).resolve().parents[1] / "build-info.json"
    if info.exists():
        value: object = json.loads(info.read_text(encoding="utf-8"))
        revision = obj(value).get("revision")
        if isinstance(revision, str) and revision.strip():
            return revision + " / desktop-progress-v1"
    return f"source-install-{__version__}; desktop-progress-v1; exact Python source hashes recorded"


def run_worker(path: Path) -> int:
    """Unexpected exceptions are logged with traceback, never disguised as device support."""
    try:

        def notify(phase: str) -> None:
            if (path / "cancel.request").exists():
                raise KeyboardInterrupt
            parts = phase.split(":", 1)
            label = LABELS.get(parts[-1], parts[-1])
            progress(path, f"{parts[0]} rows — {label}" if len(parts) == 2 else label)

        summary = compare(
            path / "evidence",
            platform.node() or "This computer",
            source_revision(),
            progress_callback=notify,
        )
        # Once the comparison returns, always finish its reports, even after cancellation.
        progress(path, "Creating HTML, Markdown and JSON reports")
        save_result_json(summary, path / "benchmark_results.json")
        with (path / "report.md").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(render(summary))
        export_html(path / "evidence", path / "report.html")
        statuses = [obj(case)["status"] for case in items(summary["cases"])]
        if "interrupted" in statuses or "not_run" in statuses:
            finish(path, "cancelled", "Cancelled. Completed evidence and reports were saved.")
            return 2
        if all(status == "ok" for status in statuses):
            finish(path, "completed", "Benchmark completed. All three cases passed their checks.")
            return 0
        finish(
            path,
            "partial",
            "Benchmark finished with unsuccessful cases. Open the report for details.",
        )
        return 1
    except KeyboardInterrupt:
        message = "Cancelled before the comparison finished. Existing evidence was retained."
        failure_reports(path, "cancelled", message)
        finish(path, "cancelled", message)
        return 2
    except Exception as error:
        # A process boundary must report a crash to its GUI. Preserve the full programming error.
        traceback.print_exc()
        message = f"Benchmark failed: {type(error).__name__}: {error}. See worker-details.log."
        failure_reports(path, "failed", message)
        finish(path, "failed", message)
        return 1
