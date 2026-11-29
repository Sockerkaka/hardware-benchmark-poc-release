"""Real source command invocations; simulated cancellation is explicitly separate."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hardware_benchmark import rf_experiment_cli as cli
from hardware_benchmark.reports.rf_validation import obj


def invoke(*args: str) -> tuple[int, dict[str, object], str]:
    result = subprocess.run(
        [sys.executable, "-m", "hardware_benchmark", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return result.returncode, obj(json.loads(result.stdout)), result.stderr


def profile(tmp_path: Path) -> Path:
    path = tmp_path / "profile with spaces.json"
    code, result, diagnostics = invoke(
        "rf-profile",
        "create",
        "--name",
        "Test",
        "--sizes",
        "1024",
        "--trials",
        "1",
        "--output",
        str(path),
    )
    assert code == 0 and result["status"] == "ok" and diagnostics == ""
    return path


def test_presets_and_profile_roundtrip(tmp_path: Path) -> None:
    code, result, _ = invoke("rf-profile", "list")
    assert code == 0 and set(obj(result["presets"])) == {"default", "repeatability"}
    path = tmp_path / "six trials.json"
    assert invoke("rf-profile", "export-preset", "repeatability", "--output", str(path))[0] == 0
    code, preview, diagnostics = invoke("rf-experiment", "preview", str(path))
    assert code == 0 and diagnostics == ""
    assert obj(preview["plan"])["estimates"] == {
        "fits": 6,
        "prediction_calls": 30,
        "warmup_calls": 6,
        "managed_array_bytes": 6457344,
        "managed_array_budget": 16777216,
        "process_memory_limit": None,
        "hard_timeout_seconds": None,
    }
    assert invoke("rf-profile", "validate", str(path))[1]["plan"] == preview["plan"]
    assert list(tmp_path.iterdir()) == [path]  # Preview creates no execution evidence.


@pytest.mark.parametrize(
    "contents",
    [
        "{}",
        '{"version":"9"}',
        '{"x":1,"x":2}',
        "not json",
        "[true]",
    ],
)
def test_invalid_profiles(tmp_path: Path, contents: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(contents)
    code, result, diagnostics = invoke("rf-profile", "validate", str(path))
    assert code == 2 and result["exit_code"] == 2 and diagnostics


def test_collisions_and_missing_input(tmp_path: Path) -> None:
    path = profile(tmp_path)
    before = path.read_bytes()
    assert invoke("rf-profile", "export-preset", "default", "--output", str(path))[0] == 1
    assert path.read_bytes() == before
    assert invoke("rf-profile", "validate", str(tmp_path / "missing"))[0] == 1
    assert (
        invoke(
            "rf-experiment",
            "run",
            str(path),
            "--output-dir",
            str(tmp_path),
            "--host-label",
            "test",
            "--source-revision",
            "test",
        )[0]
        == 1
    )
    assert path.read_bytes() == before


@pytest.mark.ml
def test_native_cli_run_and_offline_export(tmp_path: Path) -> None:
    path = profile(tmp_path)
    output = tmp_path / "run with spaces"
    args = (
        "rf-experiment",
        "run",
        str(path),
        "--output-dir",
        str(output),
        "--host-label",
        "CLI-test",
        "--source-revision",
        "test-working-source",
    )
    code, result, diagnostics = invoke(*args)
    assert code == 0 and result["coverage"] == {"ok": 1} and diagnostics
    evidence = output / "evidence"
    before = {p.name: p.read_bytes() for p in evidence.iterdir()}
    rebuilt = tmp_path / "rebuilt reports"
    assert invoke("rf-experiment", "export", str(evidence), "--output-dir", str(rebuilt))[0] == 0
    for name in ("summary.json", "report.md", "report.html"):
        assert (output / "reports" / name).read_bytes() == (rebuilt / name).read_bytes()
    assert before == {p.name: p.read_bytes() for p in evidence.iterdir()}
    assert invoke("rf-experiment", "export", str(evidence), "--output-dir", str(rebuilt))[0] == 1
    assert invoke(*args)[0] == 1


def test_argparse_errors_keep_stdout_empty() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "hardware_benchmark", "rf-experiment", "run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2 and result.stdout == "" and "required" in result.stderr


def test_simulated_cancel_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(options: cli.Options) -> tuple[int, dict[str, object]]:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "dispatch", interrupted)
    assert cli.main("rf-profile", ["list"]) == 130
    output = capsys.readouterr()
    assert obj(json.loads(output.out))["status"] == "cancelled"


def test_simulated_two_interrupts_use_shared_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hardware_benchmark.experiments import rf_supervisor
    from hardware_benchmark.experiments.rf_profiles import RFResolvedPlan

    events: list[str] = []

    class SimulatedSupervisor:
        process = None

        def start(self, plan: RFResolvedPlan, output: Path, host: str, revision: str) -> None:
            events.append("start")

        def poll(self) -> dict[str, object] | None:
            raise KeyboardInterrupt

        def cancel(self) -> None:
            events.append("cancel")

        def stop_now(self) -> dict[str, object]:
            events.append("stop-and-reap")
            return {}

    def simulated_report(evidence: Path, destination: Path) -> tuple[int, dict[str, object]]:
        events.append("report")
        return 1, {"status": "incomplete"}

    path = profile(tmp_path)
    monkeypatch.setattr(rf_supervisor, "RFSupervisor", SimulatedSupervisor)
    monkeypatch.setattr(cli, "report_result", simulated_report)
    assert (
        cli.main(
            "rf-experiment",
            [
                "run",
                str(path),
                "--output-dir",
                str(tmp_path / "cancelled"),
                "--host-label",
                "test",
                "--source-revision",
                "test",
            ],
        )
        == 130
    )
    assert events == ["start", "cancel", "stop-and-reap", "report"]


def test_core_only_preview_and_incomplete_offline_export(tmp_path: Path) -> None:
    from hardware_benchmark.experiments.rf_execution import prepare_session
    from hardware_benchmark.experiments.rf_profiles import load_profile, resolve

    path = profile(tmp_path)
    evidence = tmp_path / "unstarted"
    prepare_session(resolve(load_profile(path)), evidence, "test", "test")
    guard = """
import importlib.abc
import sys
class NoExecution(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('sklearn', 'scipy') or fullname in (
            'hardware_benchmark.experiments.rf_execution',
            'hardware_benchmark.experiments.rf_supervisor',
            'hardware_benchmark.benchmarks.random_forest',
        ):
            raise AssertionError('Offline command imported ' + fullname)
sys.meta_path.insert(0, NoExecution())
from hardware_benchmark.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
    for arguments, expected in [
        (["rf-experiment", "preview", str(path)], 0),
        (["rf-experiment", "export", str(evidence), "--output-dir", str(tmp_path / "reports")], 1),
    ]:
        result = subprocess.run(
            [sys.executable, "-c", guard, *arguments],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert result.returncode == expected, result.stderr
        assert obj(json.loads(result.stdout))["exit_code"] == expected
    summary = obj(json.loads((tmp_path / "reports/summary.json").read_text()))
    assert summary["coverage"] == {"not_run": 1}
