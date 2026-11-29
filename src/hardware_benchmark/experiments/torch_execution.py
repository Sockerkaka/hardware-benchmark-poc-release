"""Owned saved-plan CNN execution and non-destructive evidence recovery."""

import hashlib
import os
import platform
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter_ns, sleep
from uuid import uuid4

import numpy as np

from ..benchmarks.torch_runtime import load
from ..benchmarks.torch_training import Cancelled, train_trial
from ..datasets.torch_cnn import digest, generate
from ..discovery.report import collect_report
from ..reports.rf_validation import obj, require
from ..reports.validation import integer
from ..storage import save_result_json
from .rf_comparison import source_hashes
from .rf_profiles import canonical, read_json
from .torch_cnn_profiles import TorchCnnPlan, validate_plan


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    require(len(raw) <= 8 * 1024 * 1024, "evidence", "file exceeds 8 MiB")
    return hashlib.sha256(raw).hexdigest()


def atomic(value: dict[str, object], path: Path) -> None:
    temporary = path.with_name(path.name + ".pending")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(6):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.05 * (attempt + 1))  # Outside epoch timing; bounded Windows lock retry.


def prepare(plan: TorchCnnPlan, folder: Path) -> None:
    checked = validate_plan(plan.wire())
    folder.mkdir(parents=True, exist_ok=False)
    save_result_json(checked.wire(), folder / "plan.json")
    save_result_json(
        {
            "format": "torch-cnn-session-1",
            "session_id": uuid4().hex,
            "created_at": datetime.now(UTC).isoformat(),
            "plan_sha256": file_hash(folder / "plan.json"),
        },
        folder / "session.json",
    )


def read_plan(folder: Path) -> TorchCnnPlan:
    session = obj(read_json(folder / "session.json"))
    require(session.get("format") == "torch-cnn-session-1", "session", "unsupported format")
    require(
        session.get("plan_sha256") == file_hash(folder / "plan.json"), "plan", "file hash mismatch"
    )
    return validate_plan(read_json(folder / "plan.json"))


def outcomes(folder: Path) -> list[dict[str, object]]:
    plan = read_plan(folder)
    result: list[dict[str, object]] = []
    for index, slot in enumerate(plan.slots):
        path = folder / f"trial-{index}.json"
        commit = folder / f"trial-{index}.commit"
        if commit.exists():
            require(
                obj(read_json(commit)).get("sha256") == file_hash(path),
                "trial",
                "commit hash mismatch",
            )
            record = obj(read_json(path))
            require(
                canonical(record.get("slot")) == canonical(slot)
                and record.get("format") == "torch-cnn-trial-1",
                "trial",
                "slot/format mismatch",
            )
            result.append(record)
        else:
            started = (folder / f"start-{index}.json").exists()
            partial = folder / f"checkpoint-{index}.json"
            result.append(
                {
                    "format": "torch-cnn-trial-1",
                    "slot": slot,
                    "status": "interrupted" if started else "not_run",
                    "reason": "No committed outcome",
                    "observations": obj(read_json(partial)) if partial.exists() else {},
                }
            )
    return result


def persist(
    folder: Path,
    index: int,
    slot: dict[str, object],
    status: str,
    reason: str | None,
    observations: dict[str, object],
) -> None:
    path = folder / f"trial-{index}.json"
    save_result_json(
        {
            "format": "torch-cnn-trial-1",
            "slot": slot,
            "status": status,
            "reason": reason,
            "observations": observations,
        },
        path,
    )
    save_result_json({"sha256": file_hash(path)}, folder / f"trial-{index}.commit")


def execute(folder: Path) -> int:
    plan = read_plan(folder)
    save_result_json({"started_at": datetime.now(UTC).isoformat()}, folder / "worker-start.json")
    profile = obj(plan.wire()["profile"])
    context: dict[str, object] = {
        "provenance": "native",
        "python": sys.version,
        "host_architecture": platform.machine(),
        "interpreter": platform.python_compiler(),
        "os": platform.platform(),
        "hardware": collect_report(),
        "source_hashes": source_hashes(),
        "numpy": np.__version__,
        "requested_device": "cpu",
        "effective_device": None,
        "requested_threads": {"intraop": 1, "interop": 1},
        "effective_threads": None,
        "thread_environment": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
    }
    runtime = None
    status = "unavailable"
    reason: str | None = None
    try:
        start = perf_counter_ns()
        runtime = load()
        context.update(
            {
                "torch": version("torch"),
                "runtime_build": runtime.__config__.show(),
                "effective_fp32_precision": runtime.backends.fp32_precision,
                "deterministic_algorithms": True,
                "runtime_import_seconds": (perf_counter_ns() - start) / 1e9,
                "effective_device": "cpu",
                "effective_threads": {
                    "intraop": runtime.get_num_threads(),
                    "interop": runtime.get_num_interop_threads(),
                },
            }
        )
    except (ImportError, OSError, PackageNotFoundError) as error:
        reason = str(error)
    except RuntimeError as error:
        status, reason = "unsupported", str(error)
    save_result_json(context, folder / "context.json")
    if runtime is None:
        for index, slot in enumerate(plan.slots):
            persist(folder, index, slot, status, reason, {})
        return 1
    start = perf_counter_ns()
    seed = integer(profile["dataset_seed"], "dataset_seed")
    x, y = generate(seed, 0, 256)
    xe, ye = generate(seed, 3, 128)
    hashes: dict[str, object] = {}
    for name, value in (
        ("train_images", x),
        ("train_labels", y),
        ("held_images", xe),
        ("held_labels", ye),
    ):
        np.save(folder / f"{name}.npy", value, allow_pickle=False)
        hashes[name] = digest(value)
    hashes["prefix_128_images"] = digest(x[:128])
    hashes["prefix_128_labels"] = digest(y[:128])
    save_result_json(
        {"hashes": hashes, "preparation_seconds": (perf_counter_ns() - start) / 1e9},
        folder / "datasets.json",
    )

    def cancelled() -> bool:
        return (folder / "cancel.request").exists()

    failed = False
    for index, slot in enumerate(plan.slots):
        if cancelled() or failed:
            persist(folder, index, slot, "not_run", "Earlier cancellation or failure", {})
            continue
        save_result_json({"slot": slot}, folder / f"start-{index}.json")
        latest: dict[str, object] = {}

        def checkpoint(value: dict[str, object], trial_index: int = index) -> None:
            nonlocal latest
            latest = value
            atomic(value, folder / f"checkpoint-{trial_index}.json")

        try:
            size = integer(slot["size"], "size")
            latest = train_trial(
                runtime,
                x[:size],
                y[:size],
                xe,
                ye,
                integer(profile["model_seed"], "model_seed"),
                integer(slot["ordinal"], "ordinal"),
                cancelled,
                checkpoint,
            )
            persist(folder, index, slot, "ok", None, latest)
        except Cancelled as error:
            persist(folder, index, slot, "cancelled", str(error), latest)
        except ValueError as error:
            persist(folder, index, slot, "invalid_result", str(error), latest)
            failed = True
        except RuntimeError as error:
            persist(folder, index, slot, "error", str(error), latest)
            failed = True
    return 130 if cancelled() else 1 if failed else 0


class TorchCnnSupervisor:
    """Same start/poll/cancel/stop lifecycle as RF; CNN-specific evidence stays separate."""

    def __init__(self) -> None:
        self.process: subprocess.Popen[bytes] | None = None
        self.folder: Path | None = None

    def start(self, plan: TorchCnnPlan, output: Path, host: str = "", revision: str = "") -> None:
        if self.folder is not None:
            raise RuntimeError("Supervisor already owns a session")
        prepare(plan, output)
        self.folder = output.resolve()
        command = (
            [sys.executable, "--torch-cnn-worker", str(self.folder)]
            if getattr(sys, "frozen", False)
            else [
                sys.executable,
                "-m",
                "hardware_benchmark.experiments.torch_execution",
                str(self.folder),
            ]
        )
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

    def cancel(self) -> None:
        if self.folder is not None and self.process is not None and self.process.poll() is None:
            (self.folder / "cancel.request").touch(exist_ok=True)

    def poll(self) -> dict[str, object] | None:
        if self.process is None or self.folder is None or self.process.poll() is None:
            return None
        self.process.wait()
        return {"outcomes": outcomes(self.folder), "worker_exit": self.process.returncode}

    def stop_now(self) -> dict[str, object]:
        if self.process is None:
            raise RuntimeError("No owned child")
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait()
        result = self.poll()
        if result is None:
            raise RuntimeError("Worker has not exited")
        return result


def main(arguments: list[str] | None = None) -> int:
    args = sys.argv[1:] if arguments is None else arguments
    if len(args) != 1:
        return 2
    folder = Path(args[0])
    try:
        return execute(folder)
    except Exception:
        # Owned process boundary: retain traceback; parent recovers committed evidence.
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
