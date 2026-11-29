"""Simulated discovery/faults with tiny real CPU math; not native platform evidence."""

import json
from pathlib import Path

import pytest

from hardware_benchmark.cli import main
from hardware_benchmark.experiments import cnn
from hardware_benchmark.experiments.cnn_plan import parse_plan
from hardware_benchmark.reports.cnn import mapping, summarize
from hardware_benchmark.storage import save_result_json
from tests.unit.test_cnn import plan_value


@pytest.fixture
def simulated_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = Path(__file__).parents[1] / "data/reports/native_success.json"
    saved: object = json.loads(fixture.read_text(encoding="utf-8"))
    monkeypatch.setattr(cnn, "collect_report", lambda: mapping(saved)["hardware"])


def test_run_roundtrip_and_immutable_outputs(
    tmp_path: Path, simulated_discovery: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "run"
    result = cnn.run(
        parse_plan(plan_value()), output, "test", "test-source", provenance="simulated"
    )
    assert result["all_ok"] is True
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    with pytest.raises(FileExistsError):
        cnn.run(parse_plan(plan_value()), output, "test", "test-source", provenance="simulated")

    def no_training(*args: object) -> None:
        pytest.fail("offline summary must not train")

    monkeypatch.setattr(cnn, "train", no_training)
    assert summarize(output) == result
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}
    trial = output / "case-0-trial-0.json"
    value: object = json.loads(trial.read_text())
    mapping(mapping(value)["progress"])["accuracy"] = 9
    trial.write_text(json.dumps(value), encoding="utf-8")
    summary = summarize(output)
    assert summary["all_ok"] is False
    assert "invalid_report" in json.dumps(summary)


def test_cancel_keeps_partial_and_unstarted_trials(
    tmp_path: Path, simulated_discovery: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cancel(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cnn, "train", cancel)
    output = tmp_path / "cancel"
    result = cnn.run(
        parse_plan(plan_value()), output, "test", "test-source", provenance="simulated"
    )
    assert result["all_ok"] is False
    serialized = json.dumps(result)
    assert '"cancelled"' in serialized and '"not_run"' in serialized
    assert "datasets" in serialized


def test_crash_start_marker_retained(
    tmp_path: Path, simulated_discovery: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*args: object) -> None:
        raise RuntimeError("simulated programming defect")

    monkeypatch.setattr(cnn, "train", crash)
    output = tmp_path / "crash"
    with pytest.raises(RuntimeError):
        cnn.run(parse_plan(plan_value()), output, "test", "test-source", provenance="simulated")
    summary = summarize(output)
    assert summary["all_ok"] is False
    assert '"interrupted"' in json.dumps(summary)


def test_validate_cli_allocates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "plan.json"
    save_result_json(plan_value(), path)

    def no_allocation(*args: object) -> None:
        pytest.fail("preview allocated")

    monkeypatch.setattr(cnn, "generate", no_allocation)
    monkeypatch.setattr(cnn, "collect_report", lambda: pytest.fail("preview discovered"))
    assert main(["cnn", "validate", str(path)]) == 0
    assert '"trial_count": 2' in capsys.readouterr().out


def test_cli_run_and_offline_export(tmp_path: Path, simulated_discovery: None) -> None:
    path = tmp_path / "plan.json"
    save_result_json(plan_value(), path)
    output = tmp_path / "run"
    # CLI declares native; simulated discovery in this test is fixture provenance only.
    assert (
        main(
            [
                "cnn",
                "run",
                str(path),
                "--output-dir",
                str(output),
                "--host-label",
                "test",
                "--source-revision",
                "test-source",
            ]
        )
        == 0
    )
    exported = tmp_path / "export"
    assert main(["cnn", "summarize", str(output), "--output-dir", str(exported)]) == 0
    assert (output / "summary.md").read_bytes() == (exported / "summary.md").read_bytes()


@pytest.mark.parametrize("failure", [MemoryError, FloatingPointError])
def test_expected_failures_preserve_coverage(
    tmp_path: Path,
    simulated_discovery: None,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[Exception],
) -> None:
    def fail(*args: object) -> None:
        raise failure("simulated expected fault")

    monkeypatch.setattr(cnn, "train", fail)
    result = cnn.run(
        parse_plan(plan_value()), tmp_path / "failed", "test", "test-source", provenance="simulated"
    )
    from hardware_benchmark.reports.cnn import items

    assert all(mapping(row)["status"] == "error" for row in items(result["rows"]))
    assert "datasets" in json.dumps(result)


def test_write_failure_stops_before_next_trial(
    tmp_path: Path, simulated_discovery: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections.abc import Mapping

    original = cnn.save_result_json

    def fail_write(value: Mapping[str, object], destination: Path) -> None:
        if destination.name == "case-0-trial-0.json":
            raise OSError("simulated disk failure")
        original(value, destination)

    monkeypatch.setattr(cnn, "save_result_json", fail_write)
    output = tmp_path / "write-failure"
    with pytest.raises(OSError, match="disk failure"):
        cnn.run(parse_plan(plan_value()), output, "test", "test-source", provenance="simulated")
    assert not (output / "case-0-trial-1.started.json").exists()
    assert '"interrupted"' in json.dumps(summarize(output))


@pytest.mark.parametrize(
    "field,value",
    [
        ("prediction_seconds", [0.1]),
        ("completed_updates", True),
        ("train_loss", float("nan")),
        ("above_majority", "yes"),
        ("initial_model_sha256", ["x"]),
        ("phase", "train"),
    ],
)
def test_corrupt_success_excluded(
    tmp_path: Path, simulated_discovery: None, field: str, value: object
) -> None:
    output = tmp_path / "corrupt"
    cnn.run(parse_plan(plan_value()), output, "test", "test-source", provenance="simulated")
    path = output / "case-0-trial-0.json"
    raw: object = json.loads(path.read_text())
    mapping(mapping(raw)["progress"])[field] = value
    path.write_text(json.dumps(raw), encoding="utf-8")
    from hardware_benchmark.reports.cnn import items

    rows = items(summarize(output)["rows"])
    assert mapping(rows[0])["status"] == "invalid_report"
    assert mapping(rows[0])["result"] is None
    assert mapping(rows[1])["status"] == "ok"
