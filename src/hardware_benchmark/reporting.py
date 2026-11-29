"""Coordinate hardware discovery and one benchmark into a versioned run report."""

import os
import platform
from datetime import UTC, datetime
from typing import Literal, TypedDict
from uuid import uuid4

import numpy as np

from . import __version__
from .benchmarks.cpu_baseline import (
    BenchmarkConfig,
    BenchmarkPayload,
    BenchmarkValidationError,
    result_to_dict,
    run_cpu_baseline,
    validate_config,
)
from .discovery.models import HardwareReport
from .discovery.report import collect_report


class SoftwareEnvironment(TypedDict):
    application_version: str
    python_version: str
    numpy_version: str
    thread_environment: dict[str, str | None]
    effective_thread_count: int | None


class BenchmarkOutcome(TypedDict):
    status: Literal["ok", "error"]
    result: BenchmarkPayload | None
    error: str | None


class RequestedConfiguration(TypedDict):
    rows: int
    columns: int
    seed: int
    warmup_runs: int
    measured_runs: int
    max_input_bytes: int
    max_working_bytes: int


class RunReport(TypedDict):
    schema_version: Literal["1.0"]
    run_id: str
    started_at: str
    finished_at: str
    hardware: HardwareReport
    software: SoftwareEnvironment
    benchmark: BenchmarkOutcome
    requested_configuration: RequestedConfiguration
    warnings: list[str]


def collect_run(config: BenchmarkConfig | None = None) -> RunReport:
    selected: BenchmarkConfig = BenchmarkConfig() if config is None else config
    validate_config(selected)
    started_at: str = datetime.now(UTC).isoformat()
    hardware: HardwareReport = collect_report()
    warnings: list[str] = [
        "This workload is a NumPy float64 baseline, not a general CPU/ML score.",
        "Thread environment variables are recorded; effective runtime thread counts are unknown.",
    ]
    for category, outcome in hardware["collection_results"].items():
        if outcome["status"] != "ok":
            warnings.append(f"{category} discovery: {outcome['status']}: {outcome['message']}")
    benchmark: BenchmarkOutcome
    try:
        benchmark = {
            "status": "ok",
            "result": result_to_dict(run_cpu_baseline(selected)),
            "error": None,
        }
    except (MemoryError, BenchmarkValidationError) as error:
        benchmark = {"status": "error", "result": None, "error": f"{type(error).__name__}: {error}"}
    return {
        "schema_version": "1.0",
        "run_id": str(uuid4()),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "hardware": hardware,
        "software": {
            "application_version": __version__,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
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
        },
        "benchmark": benchmark,
        "requested_configuration": {
            "rows": selected.rows,
            "columns": selected.columns,
            "seed": selected.seed,
            "warmup_runs": selected.warmup_runs,
            "measured_runs": selected.measured_runs,
            "max_input_bytes": selected.max_input_bytes,
            "max_working_bytes": selected.max_working_bytes,
        },
        "warnings": warnings,
    }
