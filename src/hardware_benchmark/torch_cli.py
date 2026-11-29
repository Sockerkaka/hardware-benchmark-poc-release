"""Thin CLI for the optional typed CNN profile/execution/report services."""

import argparse
import json
import sys
import time
from pathlib import Path

from .experiments.torch_cnn_profiles import load_profile, preset, resolve
from .experiments.torch_execution import TorchCnnSupervisor
from .reports.rf_validation import obj
from .reports.torch_report import export


class Options(argparse.Namespace):
    operation: str
    profile: Path
    evidence: Path
    output: Path


def main(namespace: str, arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog=f"hardware-benchmark {namespace}")
    commands = parser.add_subparsers(dest="operation", required=True)
    if namespace == "cnn-profile":
        commands.add_parser("list")
        commands.add_parser("export-preset").add_argument("--output", type=Path, required=True)
        commands.add_parser("validate").add_argument("profile", type=Path)
    else:
        for operation in ("preview", "run"):
            command = commands.add_parser(operation)
            command.add_argument("profile", type=Path)
            if operation == "run":
                command.add_argument("--output", type=Path, required=True)
        command = commands.add_parser("export")
        command.add_argument("evidence", type=Path)
        command.add_argument("--output", type=Path, required=True)
    options: Options = parser.parse_args(arguments, namespace=Options())
    supervisor: TorchCnnSupervisor | None = None
    try:
        result: object
        code = 0
        if options.operation == "list":
            result = {"presets": ["synthetic-lines-cpu-v2"], "implemented_device": "cpu"}
        elif options.operation == "export-preset":
            with options.output.open("x", encoding="utf-8") as stream:
                stream.write(preset().source + "\n")
            result = {"profile": str(options.output.resolve())}
        elif options.operation == "export":
            result = export(options.evidence, options.output)
        else:
            profile = load_profile(options.profile)
            plan = resolve(profile)
            if options.operation == "validate":
                result = {"valid": True, "profile": profile.wire()}
            elif options.operation == "preview":
                result = plan.wire()
            else:
                options.output.mkdir(parents=True, exist_ok=False)
                supervisor = TorchCnnSupervisor()
                supervisor.start(plan, options.output / "evidence")
                cancelled = False
                while supervisor.poll() is None:
                    try:
                        time.sleep(0.1)
                    except KeyboardInterrupt:
                        if cancelled:
                            supervisor.stop_now()
                            break
                        cancelled = True
                        supervisor.cancel()
                        print(
                            "Cancellation requested; press Ctrl+C again to force stop.",
                            file=sys.stderr,
                        )
                summary = export(options.output / "evidence", options.output / "reports")
                coverage = obj(summary["coverage"])
                code = 130 if cancelled else 0 if coverage["ok"] == len(plan.slots) else 1
                result = {
                    "output": str(options.output.resolve()),
                    "coverage": coverage,
                    "exit_status": code,
                }
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return code
    except (OSError, ValueError, TypeError) as error:
        print(str(error), file=sys.stderr)
        print(json.dumps({"error": str(error), "exit_status": 2}))
        return 2
    finally:
        if (
            supervisor is not None
            and supervisor.process is not None
            and supervisor.process.poll() is None
        ):
            supervisor.stop_now()
