"""Comparison preservation, failure paths and CLI compatibility."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from hardware_benchmark import cli
from hardware_benchmark.experiments import cpu_comparison as runner
from hardware_benchmark.experiments.comparison_cases import comparison_cases
from hardware_benchmark.reports.comparison import read_manifest, read_plan, summarize_comparison
from hardware_benchmark.storage import save_result_json
from tests.support.comparisons import simulated_run


def test_serial_execution_and_fresh_directories(tmp_path: Path) -> None:
    with patch.object(runner, "collect_run", side_effect=simulated_run) as collect:
        first, success = runner.run_comparison(tmp_path, "fixture-host", provenance="simulated")
        assert success
        assert [call.args[0].rows for call in collect.call_args_list] == [128, 512, 1024]
        before = {path: path.read_bytes() for path in first.rglob("*") if path.is_file()}
        second, success = runner.run_comparison(tmp_path, "fixture-host", provenance="simulated")
    assert success and first != second
    assert all(path.read_bytes() == content for path, content in before.items())
    plan = read_plan(first / "plan.json")
    manifest = read_manifest(first / "manifest.json", plan)
    assert plan["provenance"] == "simulated"
    assert len({item["run_id"] for item in manifest["outcomes"] if item["status"] == "ok"}) == 3


def test_rejected_case_never_runs_and_valid_cases_continue(tmp_path: Path) -> None:
    cases = comparison_cases()
    invalid = replace(cases[0], config=replace(cases[0].config, max_input_bytes=1))
    with patch.object(runner, "collect_run", side_effect=simulated_run) as collect:
        directory, success = runner.run_comparison(
            tmp_path, "fixture", provenance="simulated", cases=(invalid, *cases[1:])
        )
    assert not success
    assert collect.call_count == 2
    assert not (directory / "runs/case-1.json").exists()
    summary = summarize_comparison(directory)
    assert [row["status"] for row in summary["rows"]] == ["rejected", "ok", "ok"]


def test_benchmark_error_retains_report_and_continues(tmp_path: Path) -> None:
    reports = [simulated_run(case.config) for case in comparison_cases()]
    reports[0]["benchmark"] = {
        "status": "error",
        "result": None,
        "error": "Simulated allocation failure",
    }
    with patch.object(runner, "collect_run", side_effect=reports):
        directory, success = runner.run_comparison(tmp_path, "fixture", provenance="simulated")
    assert not success
    summary = summarize_comparison(directory)
    assert [row["status"] for row in summary["rows"]] == ["error", "ok", "ok"]
    assert summary["rows"][0]["report"] is not None


def test_write_failure_stops_later_cases_and_retains_partial_file(tmp_path: Path) -> None:
    def failing_write(value: Mapping[str, object], path: Path) -> None:
        if path.name == "case-2.json":
            path.write_text("partial", encoding="utf-8")
            raise OSError("simulated disk failure")
        save_result_json(value, path)

    with (
        patch.object(runner, "collect_run", side_effect=simulated_run) as collect,
        patch.object(runner, "save_result_json", side_effect=failing_write),
    ):
        directory, success = runner.run_comparison(tmp_path, "fixture", provenance="simulated")
    assert not success and collect.call_count == 2
    assert (directory / "runs/case-2.json").read_text() == "partial"
    summary = summarize_comparison(directory)
    assert [row["status"] for row in summary["rows"]] == ["ok", "write_failed", "not_run"]
    assert "report" not in summary["manifest"]["outcomes"][1]


def test_interrupt_retains_plan_and_completed_reports(tmp_path: Path) -> None:
    first = simulated_run(comparison_cases()[0].config)
    with patch.object(runner, "collect_run", side_effect=[first, KeyboardInterrupt()]):
        directory, success = runner.run_comparison(tmp_path, "fixture", provenance="simulated")
    assert not success
    summary = summarize_comparison(directory)
    assert [row["status"] for row in summary["rows"]] == ["ok", "not_run", "not_run"]
    assert "Interrupted" in (summary["rows"][1]["reason"] or "")


def test_unexpected_exception_surfaces_with_initial_plan_retained(tmp_path: Path) -> None:
    with patch.object(runner, "collect_run", side_effect=RuntimeError("bug")):
        with pytest.raises(RuntimeError, match="bug"):
            runner.run_comparison(tmp_path, "fixture", provenance="simulated")
    directory = next(tmp_path.iterdir())
    assert (directory / "plan.json").exists()
    assert not (directory / "manifest.json").exists()


def test_plan_failure_prevents_all_execution(tmp_path: Path) -> None:
    with (
        patch.object(runner, "save_result_json", side_effect=OSError("disk")),
        patch.object(runner, "collect_run") as collect,
    ):
        with pytest.raises(OSError):
            runner.run_comparison(tmp_path, "fixture")
    collect.assert_not_called()


def test_offline_export_identical_and_collision_safe(tmp_path: Path) -> None:
    with patch.object(runner, "collect_run", side_effect=simulated_run):
        directory, _ = runner.run_comparison(tmp_path, "fixture", provenance="simulated")
    before = {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    with patch.object(runner, "collect_run", side_effect=AssertionError("must be offline")):
        assert (
            cli.main(["summarize-cpu", str(directory), "--output-dir", str(tmp_path / "export")])
            == 0
        )
        assert (
            cli.main(["summarize-cpu", str(directory), "--output-dir", str(tmp_path / "export")])
            == 1
        )
    for name in ("summary.json", "summary.md"):
        assert (tmp_path / "export" / name).read_bytes() == (
            directory / "summary" / name
        ).read_bytes()
    assert all(path.read_bytes() == content for path, content in before.items())


def test_cli_success_failure_and_arguments(tmp_path: Path) -> None:
    with patch.object(runner, "collect_run", side_effect=simulated_run):
        assert (
            cli.main(["compare-cpu", "--host-label", "fixture", "--output-dir", str(tmp_path)]) == 0
        )
    with patch.object(runner, "collect_run") as collect:
        with pytest.raises(SystemExit) as error:
            cli.main(["compare-cpu", "--host-label", " "])
        assert error.value.code == 2
        collect.assert_not_called()
    with patch.object(runner, "save_result_json", side_effect=OSError("disk")):
        assert (
            cli.main(["compare-cpu", "--host-label", "fixture", "--output-dir", str(tmp_path)]) == 1
        )


def test_duplicate_run_ids_surface_without_overwriting(tmp_path: Path) -> None:
    reports = [simulated_run(case.config) for case in comparison_cases()]
    reports[1]["run_id"] = reports[0]["run_id"]
    with patch.object(runner, "collect_run", side_effect=reports):
        with pytest.raises(ValueError, match="duplicate"):
            runner.run_comparison(tmp_path, "fixture", provenance="simulated")
    directory = next(tmp_path.iterdir())
    assert (directory / "runs/case-1.json").exists()
    assert not (directory / "runs/case-2.json").exists()
