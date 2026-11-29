"""Thin adapters for RF execution and offline export."""

import argparse
from pathlib import Path

from .reports.rf_summary import export_summary
from .reports.rf_validation import items, obj


class Options(argparse.Namespace):
    output_dir: Path
    comparison_dir: Path
    host_label: str
    source_revision: str


def rf_main(arguments: list[str], *, run: bool) -> int:
    parser = argparse.ArgumentParser(
        description="Fixed CPU random-forest pilot" if run else "Offline RF summary"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory; never overwritten"
    )
    if run:
        parser.add_argument("--host-label", required=True)
        parser.add_argument("--source-revision", required=True)
    else:
        parser.add_argument("comparison_dir", type=Path)
    options = parser.parse_args(arguments, namespace=Options())
    if run and (not options.host_label.strip() or not options.source_revision.strip()):
        parser.error("Host label and source revision must be nonblank")
    try:
        if run:
            from .experiments.rf_comparison import compare

            summary = compare(options.output_dir, options.host_label, options.source_revision)
        else:
            summary = export_summary(options.comparison_dir, options.output_dir)
    except (OSError, UnicodeError) as error:
        parser.exit(1, f"Could not read/save RF evidence: {error}\n")
    except ValueError as error:
        if run:
            raise  # Programming/configuration mistakes in execution must surface.
        parser.exit(1, f"Invalid saved RF evidence: {error}\n")
    print(f"RF summary: {(options.output_dir / 'summary.md').resolve()}")
    return 0 if all(obj(row)["status"] == "ok" for row in items(summary["cases"])) else 1
