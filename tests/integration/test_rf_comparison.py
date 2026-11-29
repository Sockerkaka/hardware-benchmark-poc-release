"""Durable comparison behavior using explicitly simulated models and hardware."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from hardware_benchmark.benchmarks.ml_runtime import RuntimeUnavailable
from hardware_benchmark.cli import main
from hardware_benchmark.datasets.random_forest import Features
from hardware_benchmark.experiments import rf_comparison as runner
from hardware_benchmark.reports.comparison import read_comparison_json
from hardware_benchmark.reports.rf_summary import export_summary, file_digest, summarize
from hardware_benchmark.reports.rf_validation import items, obj
from hardware_benchmark.storage import save_result_json
from tests.support.random_forest import FakeForest, context


@pytest.fixture
def simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "load_factory", lambda: FakeForest)
    monkeypatch.setattr(runner, "threadpools", lambda: list[object]())
    monkeypatch.setattr(runner, "collect_report", lambda: context()["hardware"])
    # The production context is native; intercepting the plan requires explicitly labeling fixtures.
    original = runner.save_result_json

    def save(value: Mapping[str, object], path: Path) -> None:
        if "context" in value:
            obj(value["context"])["provenance"] = "simulated"
        return original(value, path)

    monkeypatch.setattr(runner, "save_result_json", save)


def test_serial_saved_reports_and_deterministic_export(tmp_path: Path, simulation: None) -> None:
    directory = tmp_path / "run"
    summary = runner.compare(directory, "test | <host>", "revision")
    assert all(obj(row)["status"] == "ok" for row in items(summary["cases"]))
    exported = export_summary(directory, tmp_path / "export")
    assert exported == summary
    assert (directory / "summary.md").read_bytes() == (tmp_path / "export/summary.md").read_bytes()
    with pytest.raises(FileExistsError):
        runner.compare(directory, "test", "revision")
    reports = [obj(row)["report"] for row in items(summary["cases"])]
    assert len(set(reports)) == 3


def test_missing_runtime_records_every_case(
    tmp_path: Path, simulation: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> object:
        raise RuntimeUnavailable("simulated missing runtime")

    monkeypatch.setattr(runner, "load_factory", missing)
    summary = runner.compare(tmp_path / "run", "test", "revision")
    assert all(obj(row)["status"] == "unavailable" for row in items(summary["cases"]))
    assert not list((tmp_path / "run").glob("train-*.json"))


def test_interruption_stops_later_cases(
    tmp_path: Path, simulation: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Interrupted(FakeForest):
        def predict_proba(self, x: Features) -> NDArray[np.float64]:
            raise KeyboardInterrupt

    monkeypatch.setattr(runner, "load_factory", lambda: Interrupted)
    summary = runner.compare(tmp_path / "run", "test", "revision")
    assert [obj(row)["status"] for row in items(summary["cases"])] == [
        "interrupted",
        "not_run",
        "not_run",
    ]


def test_failed_persistence_stops_later_work(
    tmp_path: Path, simulation: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = runner.save_result_json

    def fail(value: Mapping[str, object], path: Path) -> None:
        if value["format"] == "rf_training_trial":
            raise OSError("simulated write failure")
        return original(value, path)

    monkeypatch.setattr(runner, "save_result_json", fail)
    summary = runner.compare(tmp_path / "run", "test", "revision")
    assert [obj(row)["status"] for row in items(summary["cases"])] == [
        "write_failed",
        "not_run",
        "not_run",
    ]


@pytest.mark.parametrize("damage", ["digest", "unsafe_path", "duplicate_keys", "nan", "wrong_id"])
def test_malformed_evidence_has_no_metrics(tmp_path: Path, simulation: None, damage: str) -> None:
    directory = tmp_path / "run"
    runner.compare(directory, "test", "revision")
    manifest = obj(read_comparison_json(directory / "manifest.json"))
    outcome = obj(items(manifest["outcomes"])[0])
    path = directory / str(outcome["report"])
    if damage == "unsafe_path":
        outcome["report"] = "../outside.json"
    elif damage == "digest":
        outcome["sha256"] = "0" * 64
    else:
        if damage == "wrong_id":
            trial = obj(read_comparison_json(path))
            trial["trial_id"] = "wrong"
            path.unlink()
            save_result_json(trial, path)
        else:
            path.write_text(
                '{"a":1,"a":2}' if damage == "duplicate_keys" else '{"a":NaN}', encoding="utf-8"
            )
        outcome["sha256"] = file_digest(path)
    (directory / "manifest.json").unlink()
    save_result_json(manifest, directory / "manifest.json")
    damaged = obj(items(summarize(directory)["cases"])[0])
    assert damaged["status"] == "malformed"
    assert damaged["quality"] is None and damaged["stages"] is None


def test_cli_exit_codes(tmp_path: Path, simulation: None) -> None:
    directory = tmp_path / "run"
    assert (
        main(
            [
                "compare-rf",
                "--host-label",
                "test",
                "--source-revision",
                "revision",
                "--output-dir",
                str(directory),
            ]
        )
        == 0
    )
    assert main(["summarize-rf", str(directory), "--output-dir", str(tmp_path / "export")]) == 0
    with pytest.raises(SystemExit) as syntax:
        main(["compare-rf"])
    assert syntax.value.code == 2


@pytest.mark.parametrize("field", ["context", "evaluation"])
def test_held_fixed_mismatch_separates_groups(tmp_path: Path, simulation: None, field: str) -> None:
    directory = tmp_path / "run"
    runner.compare(directory, "test", "revision")
    manifest = obj(read_comparison_json(directory / "manifest.json"))
    outcome = obj(items(manifest["outcomes"])[1])
    path = directory / str(outcome["report"])
    report = obj(read_comparison_json(path))
    if field == "context":
        obj(report["context"])["host_label"] = "different host"
    else:
        obj(report["evaluation"])["x_sha256"] = "f" * 64
    path.unlink()
    save_result_json(report, path)
    outcome["sha256"] = file_digest(path)
    (directory / "manifest.json").unlink()
    save_result_json(manifest, directory / "manifest.json")
    summary = summarize(directory)
    assert len(items(summary["groups"])) == 2
    rows = [obj(row) for row in items(summary["cases"])]
    assert [row["group"] for row in rows] == [1, 2, 1]
    assert rows[1]["reason"]


def test_programming_error_surfaces_with_plan_retained(
    tmp_path: Path, simulation: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Bug(FakeForest):
        def fit(self, x: Features, y: object) -> object:
            raise ValueError("coding error")

    monkeypatch.setattr(runner, "load_factory", lambda: Bug)
    directory = tmp_path / "run"
    with pytest.raises(ValueError, match="coding error"):
        runner.compare(directory, "test", "revision")
    assert (directory / "plan.json").exists()
    assert not (directory / "manifest.json").exists()


def test_new_estimator_and_durable_previous_trial_before_next_fit(
    tmp_path: Path,
    simulation: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / "run"
    models: list[FakeForest] = []

    def factory(**kwargs: object) -> FakeForest:
        assert (directory / "plan.json").exists()
        assert len(list(directory.glob("train-*.json"))) == len(models)
        model = FakeForest(**kwargs)
        models.append(model)
        return model

    monkeypatch.setattr(runner, "load_factory", lambda: factory)
    runner.compare(directory, "test", "revision")
    assert len(models) == 3
    assert all(model.fit_calls == 1 and model.calls == 6 for model in models)
