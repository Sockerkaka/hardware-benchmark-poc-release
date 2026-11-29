import json
from unittest.mock import patch

import numpy as np
import pytest

import hardware_benchmark.benchmarks.cpu_baseline as benchmark


def test_create_dataset_is_reproducible() -> None:
    config = benchmark.BenchmarkConfig(rows=4, columns=3, seed=11)

    first = benchmark.create_dataset(config)
    second = benchmark.create_dataset(config)

    np.testing.assert_array_equal(first, second)


def test_create_dataset_rejects_oversized_input() -> None:
    config = benchmark.BenchmarkConfig(rows=100, columns=100, max_input_bytes=1024)

    with pytest.raises(ValueError, match="exceeding the limit"):
        benchmark.create_dataset(config)


def test_run_cpu_baseline_returns_json_ready_result() -> None:
    config = benchmark.BenchmarkConfig(
        rows=4,
        columns=3,
        seed=11,
        warmup_runs=1,
        measured_runs=3,
    )

    result = benchmark.run_cpu_baseline(config)
    payload = benchmark.result_to_dict(result)

    assert result.backend == "numpy"
    assert result.shape == (4, 3)
    assert len(result.workload.samples_seconds) == 3
    assert all(sample >= 0 for sample in result.workload.samples_seconds)
    json.dumps(payload)


def test_run_workload_returns_expected_checksum() -> None:
    dataset = np.array([[1.0, 2.0], [3.0, 4.0]])

    assert benchmark.run_workload(dataset) == 30.0


def test_different_seeds_produce_different_inputs() -> None:
    first = benchmark.create_dataset(benchmark.BenchmarkConfig(rows=4, columns=3, seed=1))
    second = benchmark.create_dataset(benchmark.BenchmarkConfig(rows=4, columns=3, seed=2))
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("value", [True, False, 1.5, "4", None])
def test_integer_validation_rejects_inappropriate_types(value: object) -> None:
    with pytest.raises(TypeError):
        benchmark.require_integer(value, "rows", minimum=1)


@pytest.mark.parametrize(
    "config",
    [
        benchmark.BenchmarkConfig(rows=0),
        benchmark.BenchmarkConfig(columns=-1),
        benchmark.BenchmarkConfig(seed=-1),
        benchmark.BenchmarkConfig(warmup_runs=-1),
        benchmark.BenchmarkConfig(measured_runs=0),
        benchmark.BenchmarkConfig(max_input_bytes=0),
        benchmark.BenchmarkConfig(max_working_bytes=0),
    ],
)
def test_invalid_config_is_rejected_before_allocation(config: benchmark.BenchmarkConfig) -> None:
    with patch.object(benchmark.np.random, "Generator") as allocate:
        with pytest.raises(ValueError):
            benchmark.create_dataset(config)
    allocate.assert_not_called()


def test_working_budget_accounts_for_temporary_array() -> None:
    config = benchmark.BenchmarkConfig(
        rows=4, columns=4, max_input_bytes=128, max_working_bytes=128
    )
    with pytest.raises(ValueError, match="working limit"):
        benchmark.create_dataset(config)


@pytest.mark.parametrize("samples", [[], [-0.1], [float("nan")], [float("inf")]])
def test_invalid_timings_are_rejected(samples: list[float]) -> None:
    with pytest.raises(ValueError):
        benchmark.summarize_timings(samples)


def test_statistics_own_immutable_samples() -> None:
    samples: list[float] = [1.0, 3.0]
    stats = benchmark.summarize_timings(samples)
    samples.append(100.0)
    assert stats.samples_seconds == (1.0, 3.0)
    assert stats.mean_seconds == stats.median_seconds == 2.0


@pytest.mark.parametrize("checksum", [float("nan"), float("inf"), 31.0])
def test_checksum_validation_rejects_bad_result(checksum: float) -> None:
    with pytest.raises(benchmark.BenchmarkValidationError):
        benchmark.validate_checksum(checksum, 30.0)


def test_timing_excludes_warmup_and_reference_checking() -> None:
    config = benchmark.BenchmarkConfig(rows=2, columns=2, warmup_runs=2, measured_runs=2)
    with patch.object(benchmark, "perf_counter", side_effect=[0.0, 1.0, 10.0, 10.5, 20.0, 20.75]):
        result = benchmark.run_cpu_baseline(config)
    assert result.dataset_generation.samples_seconds == (1.0,)
    assert result.workload.samples_seconds == (0.5, 0.75)


def test_benchmark_rejects_incorrect_workload_output() -> None:
    with patch.object(benchmark, "run_workload", return_value=-100.0):
        with pytest.raises(benchmark.BenchmarkValidationError):
            benchmark.run_cpu_baseline(benchmark.BenchmarkConfig(rows=2, columns=2))
