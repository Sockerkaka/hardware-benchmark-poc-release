"""Case identities, fixed policy and allocation preflight."""

from dataclasses import replace

import pytest

from hardware_benchmark.experiments.comparison_cases import POLICY_ID, comparison_cases, preflight


def test_fixed_cases_and_budgets() -> None:
    cases = comparison_cases()
    assert [case.config.rows for case in cases] == [128, 512, 1024]
    assert [case.config.columns for case in cases] == [128, 512, 1024]
    assert preflight(cases) == (None, None, None)
    for case in cases:
        assert (
            case.case_id
            == f"numpy_cpu_sum_of_squares:1.0:{POLICY_ID}:{case.config.rows}x{case.config.columns}"
        )
        assert case.config.seed == 42
        assert (case.config.warmup_runs, case.config.measured_runs) == (2, 5)
        assert case.config.rows * case.config.columns * 16 <= case.config.max_working_bytes


@pytest.mark.parametrize(
    "field,value",
    [
        ("rows", 0),
        ("seed", 12),
        ("warmup_runs", 3),
        ("measured_runs", 6),
        ("max_input_bytes", 1),
        ("max_working_bytes", 1),
    ],
)
def test_preflight_retains_rejection_and_does_not_change_request(field: str, value: int) -> None:
    cases = comparison_cases()
    changed = replace(cases[0], config=replace(cases[0].config, **{field: value}))
    requested = (changed, *cases[1:])
    reasons = preflight(requested)
    assert reasons[0]
    assert reasons[1:] == (None, None)
    assert requested[0] == changed


def test_bad_membership_and_order_are_rejected() -> None:
    cases = comparison_cases()
    for invalid in (cases[:2], (cases[0], cases[0], cases[2]), tuple(reversed(cases))):
        with pytest.raises(ValueError):
            preflight(invalid)
