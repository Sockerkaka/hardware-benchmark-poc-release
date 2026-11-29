"""Nonblocking single-job supervisor independent of Tk widgets."""

import os
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

from .session import Outcome, failure_reports, finish, new_session, read_message, read_outcome


def worker_command(path: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--worker", str(path)]
    return [sys.executable, "-m", "hardware_benchmark.desktop", "--worker", str(path)]


class Controller:
    """Own exactly one process. Polling never waits for numerical work."""

    def __init__(self) -> None:
        self.process: subprocess.Popen[bytes] | None = None
        self.path: Path | None = None
        self.log: BinaryIO | None = None
        self.outcome: Outcome | None = None
        self.cancelling = False
        self.forced = False

    @property
    def active(self) -> bool:
        # Retain ownership until poll has reaped and finalized the previous job.
        return self.process is not None

    def start(self, parent: Path) -> Path:
        if self.active:
            raise RuntimeError("A benchmark is already running")
        self.path = new_session(parent)
        self.outcome = None
        self.cancelling = self.forced = False
        try:
            self.log = (self.path / "worker.log").open("xb")
            self.process = subprocess.Popen(
                worker_command(self.path),
                stdin=subprocess.DEVNULL,
                stdout=self.log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        except OSError as error:
            if self.log is not None:
                self.log.close()
            self.log = None
            message = f"Could not start benchmark: {error}"
            self.outcome = {"status": "failed", "message": message}
            try:
                failure_reports(self.path, "failed", message)
                self.outcome = finish(self.path, "failed", message)
            except OSError as save_error:
                self.outcome["message"] += f" Could not save final files: {save_error}"
            raise
        return self.path

    def cancel(self) -> None:
        if self.active and self.path is not None:
            (self.path / "cancel.request").touch(exist_ok=True)
            self.cancelling = True

    def stop_now(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.forced = True

    def poll(self) -> str:
        if self.process is None or self.path is None:
            return self.outcome["message"] if self.outcome else "Ready"
        code = self.process.poll()
        if code is None:
            if self.cancelling:
                return "Cancellation requested. Waiting for the current stage to finish…"
            try:
                return read_message(self.path)
            except (OSError, ValueError, TypeError):
                return "Benchmark is running; progress details are temporarily unavailable."
        self.process.wait()
        self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None
        try:
            outcome = read_outcome(self.path)
            expected = {"completed": 0, "partial": 1, "failed": 1, "cancelled": 2}
            if code != expected[outcome["status"]]:
                raise ValueError(f"Worker exit code {code} disagrees with saved outcome")
            if not all(
                (self.path / name).is_file()
                for name in ("report.html", "report.md", "benchmark_results.json")
            ):
                raise ValueError("One or more final report files are missing")
            self.outcome = outcome
        except (OSError, ValueError, TypeError) as error:
            status = "cancelled" if self.forced else "failed"
            message = (
                "Stopped immediately. The interrupted stage has no successful measurement."
                if self.forced
                else f"Benchmark process ended unexpectedly: {error}. See worker logs."
            )
            self.outcome = {"status": status, "message": message}
            try:
                failure_reports(self.path, status, message)
                # Keep the worker's outcome; supervision evidence is separate.
                if (self.path / "outcome.json").exists():
                    from ..storage import save_result_json

                    save_result_json(self.outcome, self.path / "supervisor-outcome.json")
                else:
                    self.outcome = finish(self.path, status, message)
            except OSError as save_error:
                self.outcome["message"] += f" Could not save final files: {save_error}"
        return self.outcome["message"]
