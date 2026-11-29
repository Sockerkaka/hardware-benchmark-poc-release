"""Saved fixtures exercise successful, failed, and partial-discovery outcomes."""

from hardware_benchmark.reports import validate_run_report
from tests.support.run_reports import saved_report


def test_fixture_outcomes() -> None:
    assert validate_run_report(saved_report())["benchmark"]["status"] == "ok"
    assert validate_run_report(saved_report("simulated_error"))["benchmark"]["status"] == "error"
    partial = validate_run_report(saved_report("simulated_partial"))
    assert partial["hardware"]["collection_results"]["gpu"]["status"] == "error"
