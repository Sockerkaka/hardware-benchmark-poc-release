"""Command-line entry point for a hardware snapshot and CPU baseline."""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

from .benchmarks.cpu_baseline import BenchmarkConfig, validate_config
from .reporting import collect_run
from .storage import save_result_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Discover hardware and run a NumPy CPU baseline.",
        epilog="Export a saved report: hardware-benchmark export INPUT [--output OUTPUT]. "
        "Use hardware-benchmark export --help for details.",
    )
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--columns", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measured-runs", type=int, default=5)
    parser.add_argument("--max-input-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--max-working-bytes", type=int, default=128 * 1024 * 1024)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results"),
        help="Output directory, relative to the current working directory.",
    )
    return parser


class CliOptions(argparse.Namespace):
    """Declare the types established by argparse's converters and defaults."""

    rows: int
    columns: int
    seed: int
    warmup_runs: int
    measured_runs: int
    max_input_bytes: int
    max_working_bytes: int
    output_dir: Path


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] in ("cnn-profile", "cnn-experiment"):
        from .torch_cli import main as cnn_experiment_main

        return cnn_experiment_main(arguments[0], arguments[1:])
    if arguments and arguments[0] in ("rf-profile", "rf-experiment"):
        from .rf_experiment_cli import main as experiment_main

        return experiment_main(arguments[0], arguments[1:])
    if arguments and arguments[0] == "cnn":
        from .cnn_cli import main as cnn_main

        return cnn_main(arguments[1:])
    if arguments and arguments[0] == "export-rf-html":
        from .presentation.rf_html import html_main

        return html_main(arguments[1:])
    if arguments and arguments[0] in ("compare-rf", "summarize-rf"):
        from .rf_cli import rf_main

        return rf_main(arguments[1:], run=arguments[0] == "compare-rf")
    if arguments and arguments[0] in ("compare-cpu", "summarize-cpu"):
        from .comparison_cli import compare_main, summary_main

        handler = compare_main if arguments[0] == "compare-cpu" else summary_main
        return handler(arguments[1:])
    if arguments and arguments[0] == "export":
        from .reports.export import export_main

        return export_main(arguments[1:])
    parser: argparse.ArgumentParser = build_parser()
    options: CliOptions = parser.parse_args(arguments, namespace=CliOptions())
    config = BenchmarkConfig(
        rows=options.rows,
        columns=options.columns,
        seed=options.seed,
        warmup_runs=options.warmup_runs,
        measured_runs=options.measured_runs,
        max_input_bytes=options.max_input_bytes,
        max_working_bytes=options.max_working_bytes,
    )
    try:
        validate_config(config)
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    report = collect_run(config)
    timestamp: str = datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S-%fZ")
    output_path: Path = options.output_dir / f"cpu-baseline-{timestamp}-{report['run_id']}.json"
    try:
        save_result_json(report, output_path)
    except OSError as error:
        parser.exit(1, f"Could not save the result: {error}\n")
    print(f"Benchmark status: {report['benchmark']['status']}")
    result = report["benchmark"]["result"]
    if result is not None:
        print(f"Mean workload time: {result['workload']['mean_seconds']:.9f} seconds")
    print(f"Result saved to: {output_path.resolve()}")
    return 0 if report["benchmark"]["status"] == "ok" else 1
