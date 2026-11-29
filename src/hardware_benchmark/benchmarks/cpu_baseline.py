"""NumPy float64 sum of squares, including temporary allocation and reduction.

Generation, warmup, and correctness validation are outside workload timings.
The default size is a quick smoke run, not a general CPU performance score.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, median
from time import perf_counter
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]


class BenchmarkValidationError(ValueError):
    """The measured workload returned an invalid or incorrect result."""


@dataclass(frozen=True)
class BenchmarkConfig:
    """Input limit and estimated array working-set limit are distinct budgets."""

    rows: int = 128
    columns: int = 128
    seed: int = 42
    warmup_runs: int = 2
    measured_runs: int = 5
    max_input_bytes: int = 64 * 1024 * 1024
    max_working_bytes: int = 128 * 1024 * 1024


@dataclass(frozen=True)
class TimingStats:
    samples_seconds: tuple[float, ...]
    mean_seconds: float
    median_seconds: float
    minimum_seconds: float
    maximum_seconds: float


@dataclass(frozen=True)
class BenchmarkResult:
    benchmark_name: Literal["numpy_cpu_sum_of_squares"]
    benchmark_version: Literal["1.0"]
    backend: Literal["numpy"]
    requested_device: Literal["cpu"]
    actual_device: Literal["cpu"]
    dtype: Literal["float64"]
    shape: tuple[int, int]
    seed: int
    warmup_runs: int
    measured_runs: int
    input_bytes: int
    estimated_array_working_bytes: int
    max_input_bytes: int
    max_working_bytes: int
    dataset_generation: TimingStats
    workload: TimingStats
    checksum: float
    reference_checksum: float


class TimingPayload(TypedDict):
    samples_seconds: list[float]
    mean_seconds: float
    median_seconds: float
    minimum_seconds: float
    maximum_seconds: float


class BenchmarkPayload(TypedDict):
    benchmark_name: str
    benchmark_version: str
    backend: str
    requested_device: str
    actual_device: str
    dtype: str
    shape: list[int]
    seed: int
    random_generator: str
    warmup_runs: int
    measured_runs: int
    input_bytes: int
    estimated_array_working_bytes: int
    max_input_bytes: int
    max_working_bytes: int
    timed_region: str
    dataset_generation: TimingPayload
    workload: TimingPayload
    checksum: float
    reference_checksum: float
    validation_relative_tolerance: float
    validation_absolute_tolerance: float


def require_integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def validate_config(config: BenchmarkConfig) -> None:
    rows: int = require_integer(config.rows, "rows", minimum=1)
    columns: int = require_integer(config.columns, "columns", minimum=1)
    require_integer(config.seed, "seed")
    require_integer(config.warmup_runs, "warmup_runs")
    require_integer(config.measured_runs, "measured_runs", minimum=1)
    require_integer(config.max_input_bytes, "max_input_bytes", minimum=1)
    require_integer(config.max_working_bytes, "max_working_bytes", minimum=1)
    input_bytes: int = rows * columns * np.dtype(np.float64).itemsize
    if input_bytes > config.max_input_bytes:
        raise ValueError(
            f"Input requires {input_bytes} bytes, exceeding the limit of {config.max_input_bytes} bytes."
        )
    # Input + np.square's temporary output. This is not a process peak-RSS guarantee.
    working_bytes: int = 2 * input_bytes
    if working_bytes > config.max_working_bytes:
        raise ValueError(
            f"Estimated arrays require {working_bytes} bytes, exceeding the working limit of {config.max_working_bytes} bytes."
        )


def create_dataset(config: BenchmarkConfig) -> FloatArray:
    validate_config(config)
    generator: np.random.Generator = np.random.Generator(np.random.PCG64(config.seed))
    return generator.random((config.rows, config.columns), dtype=np.float64)


def run_workload(dataset: FloatArray) -> float:
    """Time this whole operation, including allocation and Python float conversion."""
    return float(np.square(dataset).sum())


def summarize_timings(samples_seconds: Sequence[float]) -> TimingStats:
    if not samples_seconds:
        raise ValueError("At least one timing sample is required.")
    samples: tuple[float, ...] = tuple(samples_seconds)
    for sample in samples:
        if not math.isfinite(sample) or sample < 0:
            raise ValueError("Timing samples must be finite and nonnegative.")
    return TimingStats(samples, fmean(samples), median(samples), min(samples), max(samples))


def validate_checksum(checksum: float, reference: float) -> None:
    if not math.isfinite(checksum) or not math.isfinite(reference):
        raise BenchmarkValidationError("Checksum must be finite.")
    if not math.isclose(checksum, reference, rel_tol=1e-12, abs_tol=1e-12):
        raise BenchmarkValidationError(
            "Checksum does not match the independent reference reduction."
        )


def run_cpu_baseline(config: BenchmarkConfig | None = None) -> BenchmarkResult:
    selected: BenchmarkConfig = BenchmarkConfig() if config is None else config
    validate_config(selected)
    generation_start: float = perf_counter()
    dataset: FloatArray = create_dataset(selected)
    generation: TimingStats = summarize_timings([perf_counter() - generation_start])
    # Einsum provides an independently expressed reduction without the square temporary.
    reference: float = float(np.einsum("ij,ij->", dataset, dataset, optimize=False))
    for _ in range(selected.warmup_runs):
        validate_checksum(run_workload(dataset), reference)
    samples: list[float] = []
    checksum: float = 0.0
    for _ in range(selected.measured_runs):
        started: float = perf_counter()
        checksum = run_workload(dataset)
        samples.append(perf_counter() - started)
        validate_checksum(checksum, reference)
    return BenchmarkResult(
        benchmark_name="numpy_cpu_sum_of_squares",
        benchmark_version="1.0",
        backend="numpy",
        requested_device="cpu",
        actual_device="cpu",
        dtype="float64",
        shape=(selected.rows, selected.columns),
        seed=selected.seed,
        warmup_runs=selected.warmup_runs,
        measured_runs=selected.measured_runs,
        input_bytes=dataset.nbytes,
        estimated_array_working_bytes=2 * dataset.nbytes,
        max_input_bytes=selected.max_input_bytes,
        max_working_bytes=selected.max_working_bytes,
        dataset_generation=generation,
        workload=summarize_timings(samples),
        checksum=checksum,
        reference_checksum=reference,
    )


def timing_to_dict(stats: TimingStats) -> TimingPayload:
    return {
        "samples_seconds": list(stats.samples_seconds),
        "mean_seconds": stats.mean_seconds,
        "median_seconds": stats.median_seconds,
        "minimum_seconds": stats.minimum_seconds,
        "maximum_seconds": stats.maximum_seconds,
    }


def result_to_dict(result: BenchmarkResult) -> BenchmarkPayload:
    """Explicit wire format: JSON arrays are lists, with no untyped asdict boundary."""
    return {
        "benchmark_name": result.benchmark_name,
        "benchmark_version": result.benchmark_version,
        "backend": result.backend,
        "requested_device": result.requested_device,
        "actual_device": result.actual_device,
        "dtype": result.dtype,
        "shape": list(result.shape),
        "seed": result.seed,
        "random_generator": "PCG64",
        "warmup_runs": result.warmup_runs,
        "measured_runs": result.measured_runs,
        "input_bytes": result.input_bytes,
        "estimated_array_working_bytes": result.estimated_array_working_bytes,
        "max_input_bytes": result.max_input_bytes,
        "max_working_bytes": result.max_working_bytes,
        "timed_region": "square allocation + elementwise square + sum reduction + Python float conversion",
        "dataset_generation": timing_to_dict(result.dataset_generation),
        "workload": timing_to_dict(result.workload),
        "checksum": result.checksum,
        "reference_checksum": result.reference_checksum,
        "validation_relative_tolerance": 1e-12,
        "validation_absolute_tolerance": 1e-12,
    }
