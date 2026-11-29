"""Schema rules, consistency checks, and resource boundaries for imported reports."""

from copy import deepcopy

import pytest

from hardware_benchmark.reports.validation import (
    ReportValidationError,
    enforce_value_limits,
    validate_run_report,
)
from tests.support.run_reports import change, saved_report


@pytest.mark.parametrize("name", ["native_success", "simulated_error", "simulated_partial"])
def test_valid_report_is_preserved(name: str) -> None:
    report = saved_report(name)
    before = deepcopy(report)
    assert validate_run_report(report) is report
    assert report == before


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("schema_version", "2.0"),
        ("schema_version", 1),
        ("run_id", "  "),
        ("started_at", "2026-10-18T00:00:00"),
        ("finished_at", "bad date"),
        ("started_at", "2026-10-18T01:00:00+01:00"),
        ("hardware", {}),
        ("software.extra", "unexpected"),
        ("software.numpy_version", 2),
        ("software.thread_environment", []),
        ("software.thread_environment.OMP_NUM_THREADS", 1),
        ("software.effective_thread_count", False),
        ("software.effective_thread_count", 0),
        ("requested_configuration.rows", True),
        ("requested_configuration.columns", 0),
        ("requested_configuration.seed", -1),
        ("requested_configuration.warmup_runs", -1),
        ("requested_configuration.measured_runs", 0),
        ("requested_configuration.max_input_bytes", 1),
        ("requested_configuration.max_working_bytes", 1),
        ("benchmark.status", "skipped"),
        ("benchmark.error", "unexpected"),
        ("benchmark.result", None),
        ("benchmark.result.extra", None),
        ("benchmark.result.backend", "cuda"),
        ("benchmark.result.benchmark_name", "other"),
        ("benchmark.result.benchmark_version", "2.0"),
        ("benchmark.result.dtype", "float32"),
        ("benchmark.result.requested_device", "gpu"),
        ("benchmark.result.actual_device", "gpu"),
        ("benchmark.result.random_generator", "other"),
        ("benchmark.result.timed_region", "other"),
        ("benchmark.result.shape", [True, 128]),
        ("benchmark.result.shape", [128, 64]),
        ("benchmark.result.shape", [128]),
        ("benchmark.result.shape", "128x128"),
        ("benchmark.result.seed", 43),
        ("benchmark.result.warmup_runs", 3),
        ("benchmark.result.measured_runs", 4),
        ("benchmark.result.max_input_bytes", 3),
        ("benchmark.result.max_working_bytes", 3),
        ("benchmark.result.input_bytes", 1),
        ("benchmark.result.estimated_array_working_bytes", 1),
        ("benchmark.result.workload.samples_seconds", []),
        ("benchmark.result.workload.samples_seconds", [True] * 5),
        ("benchmark.result.workload.samples_seconds", [-1] * 5),
        ("benchmark.result.workload.samples_seconds", [float("inf")] * 5),
        ("benchmark.result.workload.mean_seconds", 1),
        ("benchmark.result.workload.median_seconds", 1),
        ("benchmark.result.workload.minimum_seconds", 1),
        ("benchmark.result.workload.maximum_seconds", 1),
        ("benchmark.result.dataset_generation.samples_seconds", [0, 0]),
        ("benchmark.result.checksum", float("nan")),
        ("benchmark.result.checksum", 0),
        ("benchmark.result.reference_checksum", True),
        ("benchmark.result.validation_relative_tolerance", 0),
        ("benchmark.result.validation_absolute_tolerance", 0),
        ("warnings", "warning"),
        ("warnings", [1]),
    ],
)
def test_rejects_invalid_fields(path: str, value: object) -> None:
    report = saved_report()
    change(report, path, value)
    with pytest.raises(ReportValidationError) as error:
        validate_run_report(report)
    # Container structural errors may point to the containing record.
    assert path.startswith(error.value.field_path) or error.value.field_path.startswith(path)


def test_missing_and_extra_root_fields() -> None:
    report = saved_report()
    del report["warnings"]
    with pytest.raises(ReportValidationError, match="missing=.*warnings"):
        validate_run_report(report)
    report = saved_report()
    report["extra"] = None
    with pytest.raises(ReportValidationError, match="extra=.*extra"):
        validate_run_report(report)


@pytest.mark.parametrize("value", [None, "", "  ", False])
def test_error_report_requires_message(value: object) -> None:
    report = saved_report("simulated_error")
    change(report, "benchmark.error", value)
    with pytest.raises(ReportValidationError, match="benchmark.error"):
        validate_run_report(report)


def test_error_report_cannot_contain_result() -> None:
    report = saved_report()
    change(report, "benchmark.status", "error")
    change(report, "benchmark.error", "controlled failure")
    with pytest.raises(ReportValidationError, match="benchmark.result"):
        validate_run_report(report)


def test_legacy_ids_zero_warmups_utc_z_and_clock_adjustment() -> None:
    report = saved_report()
    report["run_id"] = "historical run 1"
    report["started_at"] = "2026-10-18T12:00:01Z"
    report["finished_at"] = "2026-10-18T12:00:00Z"
    change(report, "requested_configuration.warmup_runs", 0)
    change(report, "benchmark.result.warmup_runs", 0)
    validate_run_report(report)


def test_integer_numeric_fields_and_exact_memory_budgets() -> None:
    report = saved_report()
    for group, count in (("workload", 5), ("dataset_generation", 1)):
        change(
            report,
            f"benchmark.result.{group}",
            {
                "samples_seconds": [0] * count,
                "mean_seconds": 0,
                "median_seconds": 0,
                "minimum_seconds": 0,
                "maximum_seconds": 0,
            },
        )
    for key, size in (("max_input_bytes", 128 * 128 * 8), ("max_working_bytes", 128 * 128 * 16)):
        change(report, f"requested_configuration.{key}", size)
        change(report, f"benchmark.result.{key}", size)
    validate_run_report(report)


def test_statistical_tolerance_and_even_median() -> None:
    report = saved_report()
    change(report, "requested_configuration.measured_runs", 4)
    change(report, "benchmark.result.measured_runs", 4)
    change(
        report,
        "benchmark.result.workload",
        {
            "samples_seconds": [1, 2, 3, 10],
            "mean_seconds": 4 + 1e-13,
            "median_seconds": 2.5,
            "minimum_seconds": 1,
            "maximum_seconds": 10,
        },
    )
    validate_run_report(report)


@pytest.mark.parametrize(
    ("value", "valid"),
    [
        ("a" * 65_536, True),
        ("a" * 65_537, False),
        ([None] * 10_000, True),
        ([None] * 10_001, False),
        ({str(i): None for i in range(10_000)}, True),
        ({str(i): None for i in range(10_001)}, False),
    ],
    ids=[
        "string-at-limit",
        "string-over-limit",
        "list-at-limit",
        "list-over-limit",
        "object-at-limit",
        "object-over-limit",
    ],
)
def test_container_and_string_limits(value: object, valid: bool) -> None:
    if valid:
        enforce_value_limits(value)
    else:
        with pytest.raises(ReportValidationError, match="exceeds"):
            enforce_value_limits(value)


@pytest.mark.parametrize("depth", [32, 33])
def test_depth_boundary(depth: int) -> None:
    nested: object = None
    for _ in range(depth):
        nested = [nested]
    if depth == 32:
        enforce_value_limits(nested)
    else:
        with pytest.raises(ReportValidationError, match="nesting"):
            enforce_value_limits(nested)


def test_cycle_is_bounded() -> None:
    value: list[object] = []
    value.append(value)
    with pytest.raises(ReportValidationError, match="nesting"):
        enforce_value_limits(value)


@pytest.mark.parametrize("excess", [0, 1])
def test_total_visited_values_boundary(excess: int) -> None:
    # Root + nine (list + 10,000 scalars) + (list + 9,989 scalars) = 100,000.
    value = [[None] * 10_000 for _ in range(9)] + [[None] * (9_989 + excess)]
    if excess:
        with pytest.raises(ReportValidationError, match="visited values"):
            enforce_value_limits(value)
    else:
        enforce_value_limits(value)


@pytest.mark.parametrize("count", [10_000, 10_001])
def test_sample_boundary(count: int) -> None:
    report = saved_report()
    change(report, "requested_configuration.measured_runs", count)
    change(report, "benchmark.result.measured_runs", count)
    change(
        report,
        "benchmark.result.workload",
        {
            "samples_seconds": [0] * count,
            "mean_seconds": 0,
            "median_seconds": 0,
            "minimum_seconds": 0,
            "maximum_seconds": 0,
        },
    )
    if count == 10_000:
        validate_run_report(report)
    else:
        with pytest.raises(ReportValidationError, match="container"):
            validate_run_report(report)


def test_huge_number_and_statistical_overflow_are_validation_failures() -> None:
    report = saved_report()
    change(report, "benchmark.result.checksum", 10**400)
    with pytest.raises(ReportValidationError, match="finite"):
        validate_run_report(report)
    change(report, "benchmark.result.workload.samples_seconds", [1e308] * 5)
    with pytest.raises(ReportValidationError, match="overflow"):
        validate_run_report(report)
