"""One owned RF child; cooperative cancellation and explicit terminate/reap."""

import subprocess
import sys
from pathlib import Path

from .rf_execution import prepare_session, read_manifest, recover
from .rf_profiles import RFResolvedPlan


def worker_command(folder: Path) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--rf-worker", str(folder.resolve())]
    return [sys.executable, "-m", "hardware_benchmark.experiments.rf_worker", str(folder)]


class RFSupervisor:
    """Shared supervisor; both frozen launchers support the private saved-plan route."""

    def __init__(self) -> None:
        self.process: subprocess.Popen[bytes] | None = None
        self.folder: Path | None = None
        self.forced = False
        self.result: dict[str, object] | None = None

    def start(self, plan: RFResolvedPlan, output: Path, host: str, revision: str) -> None:
        if self.folder is not None or self.process is not None:
            raise RuntimeError("This supervisor already owns a session; create a new supervisor")
        command = worker_command(output.resolve())
        prepare_session(plan, output, host, revision)
        self.folder = output.resolve()
        try:
            with (
                (output / "stdout.log").open("xb") as stdout,
                (output / "stderr.log").open("xb") as stderr,
            ):
                self.process = subprocess.Popen(
                    command,
                    stdout=stdout,
                    stderr=stderr,
                    stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except OSError:
            self.result = recover(self.folder)
            raise

    def cancel(self) -> None:
        if self.folder is None or self.process is None or self.process.poll() is not None:
            return
        (self.folder / "cancel.request").touch(exist_ok=True)

    def stop_now(self) -> dict[str, object]:
        if self.process is None:
            raise RuntimeError("No owned worker")
        if self.process.poll() is None:
            self.forced = True
            self.process.terminate()
        self.process.wait()
        result = self.poll()
        if result is None:
            raise RuntimeError("Worker did not terminate")
        return result

    def poll(self) -> dict[str, object] | None:
        if self.result is not None:
            return self.result
        if self.process is None or self.folder is None or self.process.poll() is None:
            return None
        self.process.wait()  # Reap before recovery reads incomplete evidence.
        if (self.folder / "manifest.json").exists():
            try:
                self.result = read_manifest(self.folder)
            except (ValueError, OSError):
                self.result = recover(self.folder, forced=self.forced)
        else:
            self.result = recover(self.folder, forced=self.forced)
        return self.result
