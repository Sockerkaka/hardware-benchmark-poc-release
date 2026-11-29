"""Serial bounded CNN execution with immutable plan, start markers and trial records."""

import hashlib
import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
import psutil

from .. import __version__
from ..benchmarks.cnn import train
from ..datasets.cnn import describe, generate
from ..discovery.report import collect_report
from ..reports.cnn import render, summarize, trial_identity, validate_trial
from ..storage import save_result_json
from .cnn_plan import Plan, parse_plan, preview


def context(
    host_label: str, source_revision: str, provenance: Literal["native", "simulated"]
) -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    hashes = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }
    return {
        "host_label": host_label,
        "source_revision": source_revision,
        "source_hashes": hashes,
        "provenance": provenance,
        "hardware": collect_report(),
        "runtime": {
            "application": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "psutil": psutil.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "thread_environment": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
            "effective_thread_count": None,
            "requested_device": "cpu",
            "placement": "declared_cpu_numpy_backend",
            "dtype": "float64",
        },
    }


def run(
    plan: Plan,
    directory: Path,
    host_label: str,
    source_revision: str,
    *,
    provenance: Literal["native", "simulated"] = "native",
) -> dict[str, object]:
    """New output directory required. Unexpected exceptions surface; start markers survive."""
    from time import perf_counter

    plan = parse_plan(plan.to_dict())
    if not host_label.strip() or not source_revision.strip():
        raise ValueError("Host label and source revision must be nonblank")
    directory.mkdir(parents=True, exist_ok=False)
    save_result_json(
        {
            "format": "cnn-session-1",
            "session_id": str(uuid4()),
            "created_at": datetime.now(UTC).isoformat(),
            "preview": preview(plan),
            "context": context(host_label, source_revision, provenance),
        },
        directory / "plan.json",
    )
    cancelled = False
    for index, case in enumerate(plan.cases):
        for trial in range(plan.trials):
            if cancelled:
                break
            stem = f"case-{index}-trial-{trial}"
            trial_id = trial_identity(plan, index, trial)
            save_result_json(trial_id, directory / f"{stem}.started.json")
            progress: dict[str, object] = {"phase": "generate"}
            result: dict[str, object] = {
                "format": "cnn-trial-1",
                "identity": trial_id,
                "status": "ok",
                "error": None,
                "progress": progress,
            }
            try:
                config = case.config
                started = perf_counter()
                x, y = generate(config.examples, config.rows, config.columns, config.seed, 0)
                evaluation_x, evaluation_y = generate(
                    config.evaluation_examples, config.rows, config.columns, config.seed, 1
                )
                progress["generation_seconds"] = perf_counter() - started
                progress["datasets"] = {
                    "train": describe(x, y),
                    "evaluation": describe(evaluation_x, evaluation_y),
                }
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    train(config, trial, x, y, evaluation_x, evaluation_y, progress)
            except (MemoryError, FloatingPointError) as error:
                result.update(status="error", error=f"{type(error).__name__}: {error}")
            except KeyboardInterrupt:
                result.update(status="cancelled", error="Interrupted by user")
                cancelled = True
            validate_trial(result, plan, index, trial)
            save_result_json(result, directory / f"{stem}.json")
    summary = summarize(directory)
    save_result_json(summary, directory / "summary.json")
    with (directory / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(render(summary))
    return summary
