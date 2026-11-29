"""CNN adapter for the desktop's existing owned-background-job lifecycle."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from ..experiments.torch_cnn_profiles import TorchCnnPlan, validate_plan
from ..experiments.torch_execution import TorchCnnSupervisor
from ..reports.rf_validation import obj
from ..reports.torch_report import export
from ..storage import save_result_json
from .custom_controller import CustomController
from .session import Outcome


class TorchController(CustomController):
    """Reuse cancellation, polling and completion UI state without RF evidence semantics."""

    def start_cnn(self, parent: Path, plan: TorchCnnPlan) -> Path:
        if self.active:
            raise RuntimeError("An experiment is already running")
        checked = validate_plan(plan.wire())
        path = parent.resolve() / f"cnn-{uuid4().hex}"
        path.mkdir(parents=True, exist_ok=False)
        save_result_json(checked.wire(), path / "request.json")
        self.path = path
        self.outcome = None
        self.cancel_requested.clear()
        self.force_requested.clear()
        self.message = f"Starting {len(checked.slots)} CNN training trials…"
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cnn-desktop")
        self.future = executor.submit(self._execute_cnn, path)
        executor.shutdown(wait=False)
        return path

    def _execute_cnn(self, path: Path) -> Outcome:
        from ..experiments.rf_profiles import read_json

        supervisor = TorchCnnSupervisor()
        try:
            plan = validate_plan(read_json(path / "request.json"))
            supervisor.start(plan, path / "evidence")
            while supervisor.poll() is None:
                if self.force_requested.is_set():
                    supervisor.stop_now()
                    break
                if self.cancel_requested.is_set():
                    supervisor.cancel()
                completed = len(list((path / "evidence").glob("trial-*.commit")))
                self.message = f"{completed}/{len(plan.slots)} trial outcomes saved. Each complete trial has 100 epochs."
                time.sleep(0.1)
            summary = export(path / "evidence", path / "reports")
            coverage = obj(summary["coverage"])
            outcome: Outcome = {
                "status": "cancelled"
                if self.cancel_requested.is_set() or self.force_requested.is_set()
                else "completed"
                if coverage["ok"] == len(plan.slots)
                else "partial",
                "message": f"CNN trial outcomes: {coverage}. Evidence and reports: {path}",
            }
            save_result_json(outcome, path / "outcome.json")
            return outcome
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            return {
                "status": "failed",
                "message": f"CNN session failed: {error}. Completed evidence retained at {path}",
            }
        finally:
            if supervisor.process is not None and supervisor.process.poll() is None:
                supervisor.stop_now()
