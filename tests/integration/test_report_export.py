"""Offline export behavior and protection of existing source/output artifacts."""

from pathlib import Path
from unittest.mock import patch

import pytest

from hardware_benchmark import cli, reporting
from hardware_benchmark.reports import read_run_report, render_run_markdown
from hardware_benchmark.storage import save_result_json
from tests.support.run_reports import saved_report


def test_stdout_and_file_export_are_identical_and_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source.json"
    target = tmp_path / "nested" / "result.md"
    save_result_json(saved_report(), source)
    original = source.read_bytes()
    expected = render_run_markdown(read_run_report(source))
    with (
        patch.object(cli, "collect_run", side_effect=AssertionError("benchmark executed")),
        patch.object(reporting, "collect_report", side_effect=AssertionError("discovery executed")),
        patch.object(
            reporting, "run_cpu_baseline", side_effect=AssertionError("workload executed")
        ),
    ):
        assert cli.main(["export", str(source)]) == 0
        assert capsys.readouterr().out == expected
        assert cli.main(["export", str(source), "--output", str(target)]) == 0
    assert target.read_bytes() == expected.encode("utf-8")
    assert source.read_bytes() == original


@pytest.mark.parametrize("same_as_source", [False, True])
def test_existing_output_never_overwritten(tmp_path: Path, same_as_source: bool) -> None:
    source = tmp_path / "source.json"
    save_result_json(saved_report(), source)
    target = source if same_as_source else tmp_path / "existing.md"
    if not same_as_source:
        target.write_text("keep me", encoding="utf-8")
    before = target.read_bytes()
    assert cli.main(["export", str(source), "--output", str(target)]) == 1
    assert target.read_bytes() == before


@pytest.mark.parametrize("content", ["{", "{}", "null"])
def test_invalid_input_creates_no_output(
    tmp_path: Path, content: str, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "bad.json"
    source.write_text(content, encoding="utf-8")
    target = tmp_path / "new-folder" / "report.md"
    assert cli.main(["export", str(source), "--output", str(target)]) == 1
    assert not target.parent.exists()
    captured = capsys.readouterr()
    assert captured.out == "" and "Could not export report" in captured.err


def test_missing_input_and_denied_output(tmp_path: Path) -> None:
    assert cli.main(["export", str(tmp_path / "missing")]) == 1
    source = tmp_path / "source.json"
    save_result_json(saved_report(), source)
    with patch.object(Path, "mkdir", side_effect=PermissionError("denied")):
        assert cli.main(["export", str(source), "--output", str(tmp_path / "out.md")]) == 1


@pytest.mark.parametrize("arguments", [["export"], ["export", "file", "--unknown"], ["--unknown"]])
def test_cli_syntax_errors(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2


@pytest.mark.parametrize("arguments", [["--help"], ["export", "--help"]])
def test_help_keeps_benchmark_and_export_discoverable(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 0
    assert "export" in capsys.readouterr().out.lower()
