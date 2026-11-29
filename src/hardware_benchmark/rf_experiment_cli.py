"""Thin public adapters for saved RF profiles, supervised execution and offline reports."""

import argparse
import json
import sys
import time
from pathlib import Path

from .experiments.rf_presets import presets
from .experiments.rf_profiles import create_profile, load_profile, resolve, save_profile
from .presentation.rf_experiment_render import export


class Options(argparse.Namespace):
    action: str
    input: Path
    output: Path
    output_dir: Path
    name: str
    sizes: list[int]
    trials: int
    preset: str
    host_label: str
    source_revision: str


def parser_for(namespace: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"hardware-benchmark {namespace}")
    commands = parser.add_subparsers(dest="action", required=True)
    if namespace == "rf-profile":
        commands.add_parser("list", help="List built-in starting profiles")
        preset = commands.add_parser("export-preset")
        preset.add_argument("preset", choices=tuple(presets()))
        preset.add_argument("--output", type=Path, required=True)
        create = commands.add_parser("create")
        create.add_argument("--name", required=True)
        create.add_argument("--sizes", type=int, nargs="+", required=True)
        create.add_argument("--trials", type=int, required=True)
        create.add_argument("--output", type=Path, required=True)
        commands.add_parser("validate").add_argument("input", type=Path)
    else:
        commands.add_parser("preview").add_argument("input", type=Path)
        run = commands.add_parser("run")
        run.add_argument("input", type=Path)
        run.add_argument("--output-dir", type=Path, required=True)
        run.add_argument("--host-label", required=True)
        run.add_argument("--source-revision", required=True)
        rebuild = commands.add_parser("export")
        rebuild.add_argument("input", type=Path, help="Saved evidence directory")
        rebuild.add_argument("--output-dir", type=Path, required=True)
    return parser


def report_result(evidence: Path, destination: Path) -> tuple[int, dict[str, object]]:
    summary = export(evidence, destination)
    complete = all(row["status"] == "ok" for row in summary["trials"])
    return (0 if complete else 1), {
        "status": "ok" if complete else "incomplete",
        "coverage": summary["coverage"],
        "evidence": str(evidence.resolve()),
        "artifacts": {
            name: str((destination / name).resolve())
            for name in ("summary.json", "report.md", "report.html")
        },
    }


def run_profile(options: Options) -> tuple[int, dict[str, object]]:
    # Import execution only here: preview/export require neither runtime nor discovery.
    from .experiments.rf_supervisor import RFSupervisor

    plan = resolve(load_profile(options.input))
    if not options.host_label.strip() or not options.source_revision.strip():
        raise ValueError("host-label and source-revision must be nonblank")
    output = options.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    supervisor = RFSupervisor()
    cancelled = False
    try:
        supervisor.start(plan, output / "evidence", options.host_label, options.source_revision)
        print(f"Running {len(plan.slots)} trials; evidence: {output / 'evidence'}", file=sys.stderr)
        while True:
            try:
                if supervisor.poll() is not None:
                    break
                time.sleep(0.1)
            except KeyboardInterrupt:
                if cancelled:
                    supervisor.stop_now()
                    break
                cancelled = True
                supervisor.cancel()
                print("Cancellation requested; Ctrl+C again forces stop.", file=sys.stderr)
    finally:
        # Do not orphan an owned child after an adapter error or startup interruption.
        if supervisor.process is not None and supervisor.process.poll() is None:
            supervisor.stop_now()
    code, result = report_result(output / "evidence", output / "reports")
    if cancelled:
        result["status"] = "cancelled"
        return 130, result
    return code, result


def dispatch(options: Options) -> tuple[int, dict[str, object]]:
    if options.action == "list":
        return 0, {"status": "ok", "presets": {k: p.wire() for k, p in presets().items()}}
    if options.action in ("create", "export-preset"):
        profile = (
            presets()[options.preset]
            if options.action == "export-preset"
            else create_profile(options.name, options.sizes, options.trials)
        )
        save_profile(profile, options.output)
        return 0, {"status": "ok", "profile": str(options.output.resolve())}
    if options.action in ("validate", "preview"):
        plan = resolve(load_profile(options.input))
        return 0, {"status": "ok", "plan": plan.wire()}
    if options.action == "run":
        return run_profile(options)
    return report_result(options.input, options.output_dir)


def main(namespace: str, arguments: list[str]) -> int:
    options = parser_for(namespace).parse_args(arguments, namespace=Options())
    try:
        code, result = dispatch(options)
    except (ValueError, TypeError, UnicodeError) as error:
        code, result = 2, {"status": "error", "reason": str(error)}
        print(str(error), file=sys.stderr)
    except (OSError, RuntimeError) as error:
        code, result = 1, {"status": "error", "reason": str(error)}
        print(str(error), file=sys.stderr)
    except KeyboardInterrupt:
        code, result = 130, {"status": "cancelled", "reason": "Interrupted by user"}
    print(
        json.dumps(
            {
                "format": "rf_command_result",
                "version": "1.0",
                "command": f"{namespace} {options.action}",
                "exit_code": code,
                **result,
            },
            allow_nan=False,
        )
    )
    return code
