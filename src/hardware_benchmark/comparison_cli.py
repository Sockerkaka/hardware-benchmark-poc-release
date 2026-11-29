"""CLI adapters for execution and offline comparison export."""

import argparse
import sys
from pathlib import Path

from .experiments.cpu_comparison import run_comparison, save_summary


class ComparisonOptions(argparse.Namespace):
    host_label: str
    source_revision: str
    output_dir: Path


class SummaryOptions(argparse.Namespace):
    input: Path
    output_dir: Path


def compare_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="hardware-benchmark compare-cpu", description="Run the fixed CPU size comparison."
    )
    parser.add_argument(
        "--host-label", required=True, help="Operator-assigned local label; review before sharing."
    )
    parser.add_argument(
        "--source-revision",
        default="unknown",
        help="Operator-declared code revision; defaults to unknown.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results"))
    options: ComparisonOptions = parser.parse_args(argv, namespace=ComparisonOptions())
    if not options.host_label.strip() or not options.source_revision.strip():
        parser.error("Host label and source revision must be nonblank.")
    try:
        directory, succeeded = run_comparison(
            options.output_dir, options.host_label, options.source_revision
        )
    except OSError as error:
        print(
            f"Could not persist comparison; inspect retained artifacts in {options.output_dir}: {error}",
            file=sys.stderr,
        )
        return 1
    print(f"Comparison saved to: {directory.resolve()}")
    print(f"Comparison status: {'ok' if succeeded else 'incomplete or failed'}")
    return 0 if succeeded else 1


def summary_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="hardware-benchmark summarize-cpu",
        description="Rebuild a comparison from saved evidence, offline.",
    )
    parser.add_argument(
        "input", type=Path, help="Comparison directory containing plan.json and manifest.json."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New directory for summary.json and summary.md.",
    )
    options: SummaryOptions = parser.parse_args(argv, namespace=SummaryOptions())
    try:
        succeeded = save_summary(options.input, options.output_dir)
    except (OSError, ValueError) as error:
        print(f"Could not summarize comparison: {error}", file=sys.stderr)
        return 1
    print(f"Summary saved to: {options.output_dir.resolve()}")
    return 0 if succeeded else 1
