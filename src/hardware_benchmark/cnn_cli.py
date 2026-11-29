"""CNN plan validation, execution and offline summary CLI adapters."""

import argparse
import json
from pathlib import Path

from .experiments.cnn_plan import parse_plan, preview, read_json
from .reports.cnn import render, summarize
from .storage import save_result_json


class Options(argparse.Namespace):
    action: str
    input: Path
    output_dir: Path | None
    host_label: str | None
    source_revision: str | None


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Bounded NumPy CPU CNN experiments")
    parser.add_argument("action", choices=("validate", "run", "summarize"))
    parser.add_argument(
        "input", type=Path, help="Plan JSON, or saved session directory for summarize"
    )
    parser.add_argument("--output-dir", type=Path, help="New directory; never overwritten")
    parser.add_argument("--host-label")
    parser.add_argument("--source-revision")
    options = parser.parse_args(arguments, namespace=Options())
    if options.action != "validate" and options.output_dir is None:
        parser.error("--output-dir is required for run/summarize")
    if options.action == "run" and (not options.host_label or not options.source_revision):
        parser.error("run requires --host-label and --source-revision")
    try:
        if options.action == "summarize":
            summary = summarize(options.input)
            if options.output_dir is None:
                raise ValueError("Missing output directory")
            options.output_dir.mkdir(parents=True, exist_ok=False)
            save_result_json(summary, options.output_dir / "summary.json")
            with (options.output_dir / "summary.md").open(
                "x", encoding="utf-8", newline="\n"
            ) as stream:
                stream.write(render(summary))
        else:
            plan = parse_plan(read_json(options.input))
            if options.action == "validate":
                print(json.dumps(preview(plan), indent=2, allow_nan=False))
                return 0
            from .experiments.cnn import run

            if (
                options.output_dir is None
                or options.host_label is None
                or options.source_revision is None
            ):
                raise ValueError("Missing run arguments")
            summary = run(plan, options.output_dir, options.host_label, options.source_revision)
    except (OSError, UnicodeError, ValueError, TypeError) as error:
        print(json.dumps({"status": "error", "reason": str(error)}))
        return 1
    print(
        json.dumps(
            {
                "status": "ok" if summary["all_ok"] else "incomplete",
                "summary": str((options.output_dir / "summary.json").resolve()),
            }
        )
    )
    return 0 if summary["all_ok"] else 1
