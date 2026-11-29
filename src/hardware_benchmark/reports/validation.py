"""Validate existing schema 1.0 without repairing or executing imported data."""

import math
from datetime import datetime, timedelta
from statistics import fmean, median
from typing import cast

from ..benchmarks.cpu_baseline import BenchmarkConfig, BenchmarkPayload, validate_config
from ..discovery.report import validate_report
from ..reporting import RunReport

MAX_DEPTH = 32
MAX_CONTAINER_ITEMS = 10_000
MAX_VALUES = 100_000
MAX_STRING_LENGTH = 65_536
MAX_SAMPLES = 10_000
TIMED_REGION = "square allocation + elementwise square + sum reduction + Python float conversion"


class ReportValidationError(ValueError):
    """An imported report violates its schema or bounded traversal policy."""

    def __init__(self, field_path: str, message: str) -> None:
        self.field_path = field_path
        super().__init__(f"{field_path}: {message}")


class ReportLimitError(ReportValidationError):
    """A decoded value exceeds the import policy rather than a schema field rule."""


def enforce_value_limits(value: object) -> None:
    """Bound traversal before schema work; cycles terminate at the depth limit."""
    pending: list[tuple[object, int]] = [(value, 1)]
    visited = 0
    while pending:
        item, depth = pending.pop()
        visited += 1
        if visited > MAX_VALUES:
            raise ReportLimitError("$", f"exceeds {MAX_VALUES} visited values")
        if isinstance(item, str) and len(item) > MAX_STRING_LENGTH:
            raise ReportLimitError("$", f"string exceeds {MAX_STRING_LENGTH} characters")
        if isinstance(item, (dict, list)):
            if depth > MAX_DEPTH:
                raise ReportLimitError("$", f"nesting exceeds {MAX_DEPTH}")
            container = cast(dict[object, object] | list[object], item)
            if len(container) > MAX_CONTAINER_ITEMS:
                raise ReportLimitError("$", f"container exceeds {MAX_CONTAINER_ITEMS} items")
            if isinstance(item, dict):
                mapping = cast(dict[object, object], item)
                for key, child in mapping.items():
                    if not isinstance(key, str):
                        raise ReportValidationError("$", "object keys must be strings")
                    pending.append((key, depth + 1))
                    pending.append((child, depth + 1))
            else:
                pending.extend((child, depth + 1) for child in cast(list[object], item))
        elif item is not None and not isinstance(item, (str, int, float, bool)):
            raise ReportValidationError("$", "value is not a JSON value")


def record(value: object, path: str, keys: set[str]) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ReportValidationError(path, "expected an object")
    result = cast(dict[str, object], value)  # Keys checked by bounded traversal.
    if set(result) != keys:
        missing = sorted(keys - set(result))
        extra = sorted(set(result) - keys)
        raise ReportValidationError(path, f"fields differ; missing={missing}, extra={extra}")
    return result


def text(value: object, path: str, *, nonblank: bool = False) -> str:
    if not isinstance(value, str) or (nonblank and not value.strip()):
        raise ReportValidationError(
            path, "expected a nonblank string" if nonblank else "expected a string"
        )
    return value


def integer(value: object, path: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ReportValidationError(path, f"expected an integer >= {minimum}")
    return value


def number(value: object, path: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReportValidationError(path, "expected a finite number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ReportValidationError(path, "number is outside the finite range") from error
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise ReportValidationError(
            path,
            "expected a finite, nonnegative number" if nonnegative else "expected a finite number",
        )
    return result


def timestamp(value: object, path: str) -> datetime:
    raw = text(value, path, nonblank=True)
    try:
        result = datetime.fromisoformat(raw)
    except ValueError as error:
        raise ReportValidationError(path, "expected an ISO 8601 UTC timestamp") from error
    if result.utcoffset() != timedelta(0):
        raise ReportValidationError(path, "timestamp must include the UTC timezone")
    return result


def validate_timing(value: object, path: str, count: int) -> None:
    fields = {
        "samples_seconds",
        "mean_seconds",
        "median_seconds",
        "minimum_seconds",
        "maximum_seconds",
    }
    timing = record(value, path, fields)
    raw = timing["samples_seconds"]
    if not isinstance(raw, list):
        raise ReportValidationError(f"{path}.samples_seconds", "expected an array")
    samples_raw = cast(list[object], raw)
    if len(samples_raw) != count or not 1 <= len(samples_raw) <= MAX_SAMPLES:
        raise ReportValidationError(
            f"{path}.samples_seconds", f"expected {count} samples, at most {MAX_SAMPLES}"
        )
    samples = [
        number(item, f"{path}.samples_seconds[{index}]", nonnegative=True)
        for index, item in enumerate(samples_raw)
    ]
    try:
        expected = (fmean(samples), median(samples), min(samples), max(samples))
    except OverflowError as error:
        raise ReportValidationError(path, "timing statistics overflow") from error
    for key, calculated in zip(
        ("mean_seconds", "median_seconds", "minimum_seconds", "maximum_seconds"),
        expected,
        strict=True,
    ):
        supplied = number(timing[key], f"{path}.{key}", nonnegative=True)
        if not math.isfinite(calculated) or not math.isclose(
            supplied, calculated, rel_tol=1e-12, abs_tol=1e-15
        ):
            raise ReportValidationError(f"{path}.{key}", "does not agree with the recorded samples")


def validate_result(value: object, config: BenchmarkConfig) -> None:
    path = "benchmark.result"
    result = record(value, path, set(BenchmarkPayload.__annotations__))
    literals = {
        "benchmark_name": "numpy_cpu_sum_of_squares",
        "benchmark_version": "1.0",
        "backend": "numpy",
        "requested_device": "cpu",
        "actual_device": "cpu",
        "dtype": "float64",
        "random_generator": "PCG64",
        "timed_region": TIMED_REGION,
    }
    for key, expected in literals.items():
        if result[key] != expected:
            raise ReportValidationError(f"{path}.{key}", f"expected {expected!r}")
    shape = result["shape"]
    if not isinstance(shape, list):
        raise ReportValidationError(f"{path}.shape", "expected [rows, columns]")
    shape_values = cast(list[object], shape)
    if len(shape_values) != 2:
        raise ReportValidationError(f"{path}.shape", "expected [rows, columns]")
    for index, expected in enumerate((config.rows, config.columns)):
        if integer(shape_values[index], f"{path}.shape[{index}]", 1) != expected:
            raise ReportValidationError(
                f"{path}.shape[{index}]", "does not match requested configuration"
            )
    quantities = {
        "seed": config.seed,
        "warmup_runs": config.warmup_runs,
        "measured_runs": config.measured_runs,
        "max_input_bytes": config.max_input_bytes,
        "max_working_bytes": config.max_working_bytes,
        "input_bytes": config.rows * config.columns * 8,
        "estimated_array_working_bytes": config.rows * config.columns * 16,
    }
    for key, expected in quantities.items():
        if integer(result[key], f"{path}.{key}") != expected:
            raise ReportValidationError(
                f"{path}.{key}", "does not match the request or calculated array size"
            )
    validate_timing(result["workload"], f"{path}.workload", config.measured_runs)
    validate_timing(result["dataset_generation"], f"{path}.dataset_generation", 1)
    for key in ("validation_relative_tolerance", "validation_absolute_tolerance"):
        if number(result[key], f"{path}.{key}") != 1e-12:
            raise ReportValidationError(f"{path}.{key}", "expected 1e-12")
    checksum = number(result["checksum"], f"{path}.checksum")
    reference = number(result["reference_checksum"], f"{path}.reference_checksum")
    if not math.isclose(checksum, reference, rel_tol=1e-12, abs_tol=1e-12):
        raise ReportValidationError(f"{path}.checksum", "does not match the recorded reference")


def validate_run_report(value: object) -> RunReport:
    """Return the same object after complete schema validation; never coerce or repair."""
    enforce_value_limits(value)
    report = record(value, "$", set(RunReport.__annotations__))
    if report["schema_version"] != "1.0":
        raise ReportValidationError("schema_version", "supported run-report schema is '1.0'")
    text(report["run_id"], "run_id", nonblank=True)
    timestamp(report["started_at"], "started_at")
    timestamp(report["finished_at"], "finished_at")
    try:
        validate_report(report["hardware"])
    except (TypeError, ValueError, OverflowError) as error:
        # Discovery's existing validator exposes messages, not nested field paths.
        raise ReportValidationError("hardware", str(error)) from error
    software = record(
        report["software"],
        "software",
        {
            "application_version",
            "python_version",
            "numpy_version",
            "thread_environment",
            "effective_thread_count",
        },
    )
    for key in ("application_version", "python_version", "numpy_version"):
        text(software[key], f"software.{key}")
    threads = software["thread_environment"]
    if not isinstance(threads, dict):
        raise ReportValidationError("software.thread_environment", "expected an object")
    for key, item in cast(dict[str, object], threads).items():
        if item is not None:
            text(item, f"software.thread_environment.{key}")
    if software["effective_thread_count"] is not None:
        integer(software["effective_thread_count"], "software.effective_thread_count", 1)
    request = record(
        report["requested_configuration"],
        "requested_configuration",
        set(BenchmarkConfig.__annotations__),
    )
    counts = {
        key: integer(
            item, f"requested_configuration.{key}", 0 if key in ("seed", "warmup_runs") else 1
        )
        for key, item in request.items()
    }
    config = BenchmarkConfig(**counts)
    try:
        validate_config(config)
    except (TypeError, ValueError) as error:
        raise ReportValidationError("requested_configuration", str(error)) from error
    outcome = record(report["benchmark"], "benchmark", {"status", "result", "error"})
    if outcome["status"] == "ok":
        if outcome["error"] is not None:
            raise ReportValidationError("benchmark.error", "must be null for a successful run")
        validate_result(outcome["result"], config)
    elif outcome["status"] == "error":
        if outcome["result"] is not None:
            raise ReportValidationError("benchmark.result", "must be null for a failed run")
        text(outcome["error"], "benchmark.error", nonblank=True)
    else:
        raise ReportValidationError("benchmark.status", "expected 'ok' or 'error'")
    warnings = report["warnings"]
    if not isinstance(warnings, list):
        raise ReportValidationError("warnings", "expected an array")
    for index, warning in enumerate(cast(list[object], warnings)):
        text(warning, f"warnings[{index}]")
    # Every field was checked above; this cast bridges runtime checks to the TypedDict.
    return cast(RunReport, value)
