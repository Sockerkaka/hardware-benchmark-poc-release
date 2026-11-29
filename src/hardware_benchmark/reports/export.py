"""Thin offline export command, separate from benchmark orchestration."""

import argparse
import sys
from pathlib import Path

from .markdown import render_run_markdown
from .reader import ReportReadError, read_run_report
from .validation import ReportValidationError


class ExportOptions(argparse.Namespace):
    input: Path
    output: Path | None


def export_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="hardware-benchmark export",
        description="Read a saved JSON report and export readable Markdown without running a benchmark.",
    )
    parser.add_argument("input", type=Path, help="Existing schema 1.0 JSON report.")
    parser.add_argument(
        "--output", type=Path, help="New Markdown file; omit to print Markdown to stdout."
    )
    options: ExportOptions = parser.parse_args(argv, namespace=ExportOptions())
    try:
        markdown = render_run_markdown(read_run_report(options.input))
        if options.output is None:
            sys.stdout.write(markdown)
        else:
            options.output.parent.mkdir(parents=True, exist_ok=True)
            with options.output.open("x", encoding="utf-8", newline="\n") as destination:
                destination.write(markdown)
    except (OSError, UnicodeError, ReportReadError, ReportValidationError) as error:
        print(f"Could not export report: {error}", file=sys.stderr)
        return 1
    if options.output is not None:
        print(f"Markdown report saved to: {options.output.resolve()}")
    return 0
