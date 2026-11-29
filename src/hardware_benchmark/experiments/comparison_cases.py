"""The fixed CPU size policy, with preflight before any measurement."""

from dataclasses import dataclass

from ..benchmarks.cpu_baseline import BenchmarkConfig, validate_config
from ..reporting import RequestedConfiguration

POLICY_ID = "cpu-size-smoke-v2"
SIZES = (128, 512, 1024)


@dataclass(frozen=True)
class ComparisonCase:
    case_id: str
    config: BenchmarkConfig


def configuration(config: BenchmarkConfig) -> RequestedConfiguration:
    """Explicit wire representation shared by plans and request matching."""
    return {
        "rows": config.rows,
        "columns": config.columns,
        "seed": config.seed,
        "warmup_runs": config.warmup_runs,
        "measured_runs": config.measured_runs,
        "max_input_bytes": config.max_input_bytes,
        "max_working_bytes": config.max_working_bytes,
    }


def comparison_cases() -> tuple[ComparisonCase, ...]:
    return tuple(
        ComparisonCase(
            f"numpy_cpu_sum_of_squares:1.0:{POLICY_ID}:{size}x{size}",
            BenchmarkConfig(rows=size, columns=size),
        )
        for size in SIZES
    )


def preflight(cases: tuple[ComparisonCase, ...]) -> tuple[str | None, ...]:
    """Preserve invalid requests as rejections; never silently repair them."""
    expected = comparison_cases()
    if len(cases) != len(expected):
        raise ValueError("The fixed policy requires exactly three cases.")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Duplicate case IDs.")
    reasons: list[str | None] = []
    for case, prescribed in zip(cases, expected, strict=True):
        if case.case_id != prescribed.case_id:
            raise ValueError("Case IDs/order do not match the fixed policy.")
        try:
            validate_config(case.config)
        except (TypeError, ValueError) as error:
            reasons.append(str(error))
            continue
        reasons.append(
            None if case.config == prescribed.config else "Configuration differs from policy."
        )
    return tuple(reasons)
