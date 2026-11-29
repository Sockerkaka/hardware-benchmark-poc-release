"""Single custom session; worker supervision and reporting never run on Tk's loop."""

import platform
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

from ..experiments.rf_profiles import RFResolvedPlan, read_json, validate_plan
from ..experiments.rf_supervisor import RFSupervisor, worker_command
from ..presentation.rf_experiment_render import export
from ..reports.rf_validation import fixed, obj
from ..storage import save_result_json
from .session import Outcome
from .worker import source_revision


class CustomController:
    """One owned child; UI observes messages and requests stop through events."""

    def __init__(self) -> None:
        self.path: Path | None = None
        self.outcome: Outcome | None = None
        self.message = "Preview a profile before starting."
        self.future: Future[Outcome] | None = None
        self.cancel_requested = Event()
        self.force_requested = Event()

    @property
    def active(self) -> bool:
        return self.future is not None

    def start(self, parent: Path, plan: RFResolvedPlan) -> Path:
        if self.active:
            raise RuntimeError("A custom experiment is already running")
        checked = validate_plan(plan.wire())
        path = parent.resolve() / f"custom-{uuid4().hex}"
        worker_command(path / "evidence")  # Resolve the owned worker route before creating files.
        path.mkdir(parents=True, exist_ok=False)
        save_result_json(
            {"format": "desktop_rf_session", "version": "2.0", "plan": checked.wire()},
            path / "request.json",
        )
        self.path = path
        self.outcome = None
        self.cancel_requested.clear()
        self.force_requested.clear()
        self.message = f"Starting {len(checked.slots)} independent trials…"
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rf-desktop")
        self.future = executor.submit(self._execute, path)
        executor.shutdown(wait=False)
        return path

    def cancel(self) -> None:
        if self.active:
            self.cancel_requested.set()

    def stop_now(self) -> None:
        if self.active:
            self.force_requested.set()

    def poll(self) -> str:
        if self.future is not None and self.future.done():
            try:
                self.outcome = self.future.result()
            except Exception as error:
                # Keep the UI usable even if background cleanup itself fails.
                self.outcome = {
                    "status": "failed",
                    "message": f"Background session failed: {error}. Evidence: {self.path}",
                }
            self.future = None
            self.message = self.outcome["message"]
        return self.message

    def _execute(self, path: Path) -> Outcome:
        supervisor = RFSupervisor()
        try:
            request = obj(read_json(path / "request.json"))
            fixed(set(request), {"format", "version", "plan"}, "request fields")
            fixed(request["format"], "desktop_rf_session", "format")
            fixed(request["version"], "2.0", "version")
            plan = validate_plan(request["plan"])
            supervisor.start(
                plan, path / "evidence", platform.node() or "unknown", source_revision()
            )
            while supervisor.poll() is None:
                if self.force_requested.is_set():
                    supervisor.stop_now()
                    break
                if self.cancel_requested.is_set():
                    supervisor.cancel()
                committed = sum(
                    (path / "evidence" / f"trial-{slot.index}.json.commit").is_file()
                    for slot in plan.slots
                )
                current = next(
                    (
                        slot
                        for slot in plan.slots
                        if (path / "evidence" / f"start-{slot.index}.json").is_file()
                        and not (path / "evidence" / f"trial-{slot.index}.json.commit").is_file()
                    ),
                    None,
                )
                detail = (
                    f"Trial {current.index}: {current.rows:,} rows, repeat {current.repetition}. "
                    if current
                    else ""
                )
                prefix = "Cancellation requested. " if self.cancel_requested.is_set() else ""
                self.message = (
                    f"{prefix}{committed}/{len(plan.slots)} trial outcomes saved. {detail}"
                    "Waiting for the current stage; completed evidence is retained."
                )
                time.sleep(0.1)
            self.message = "Saving JSON, Markdown and HTML reports…"
            summary = export(path / "evidence", path / "reports")
            counts = summary["coverage"]
            completed = counts.get("ok", 0)
            outcome: Outcome = {
                "status": (
                    "cancelled"
                    if self.cancel_requested.is_set() or self.force_requested.is_set()
                    else "completed"
                    if completed == len(plan.slots)
                    else "partial"
                ),
                "message": f"{completed}/{len(plan.slots)} successful trials. Outcomes: "
                + ", ".join(f"{key}: {value}" for key, value in counts.items())
                + f". Results: {path}",
            }
            save_result_json(outcome, path / "outcome.json")
            return outcome
        except Exception as error:
            # Owned background-job boundary: surface errors, retain traceback and raw files.
            outcome = {
                "status": "failed",
                "message": f"Could not finish: {error}. Evidence: {path}",
            }
            if supervisor.process is not None and supervisor.process.poll() is None:
                try:
                    supervisor.stop_now()
                except OSError as stop_error:
                    outcome["message"] += f" Could not reap worker: {stop_error}"
            try:
                if (
                    (supervisor.process is None or supervisor.process.poll() is not None)
                    and (path / "evidence/plan.json").is_file()
                    and not (path / "reports").exists()
                ):
                    export(path / "evidence", path / "reports")
            except (OSError, ValueError, TypeError) as report_error:
                outcome["message"] += f" Could not export reports: {report_error}"
            try:
                (path / "desktop-error.log").write_text(traceback.format_exc(), encoding="utf-8")
                save_result_json(outcome, path / "desktop-error.json")
            except OSError as save_error:
                outcome["message"] += f" Could not save diagnostics: {save_error}"
            return outcome
        finally:
            if supervisor.process is not None and supervisor.process.poll() is None:
                supervisor.stop_now()
