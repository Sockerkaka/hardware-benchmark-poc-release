"""CNN contract tests run without installing the optional runtime."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hardware_benchmark.datasets.torch_cnn import digest, generate
from hardware_benchmark.experiments.rf_profiles import canonical
from hardware_benchmark.experiments.torch_cnn_profiles import (
    load_profile,
    preset,
    resolve,
    validate_plan,
    validate_profile,
)
from hardware_benchmark.experiments.torch_execution import outcomes, persist, prepare
from hardware_benchmark.reports.torch_report import export, statistic, summarize
from hardware_benchmark.storage import save_result_json


@pytest.mark.parametrize(
    "field,value",
    [
        ("format", "torch-cnn-profile-99"),
        ("training_sizes", [127]),
        ("training_sizes", [128, 128]),
        ("training_sizes", [True]),
        ("trials_per_case", True),
        ("trials_per_case", 4),
        ("dataset_seed", -1),
        ("model_seed", 2147483648),
        ("question", ""),
        ("optimizer", "RandomForest"),
    ],
)
def test_strict_profile(field: str, value: object) -> None:
    profile = preset().wire()
    profile[field] = value
    with pytest.raises((TypeError, ValueError)):
        validate_profile(canonical(profile))


@pytest.mark.parametrize(
    "source",
    ['{"format":1,"format":2}', '{"x":NaN}', "[" * 40 + "]" * 40, " " * 65537],
    ids=["duplicate", "nonfinite", "depth", "size"],
)
def test_bad_json(source: str) -> None:
    with pytest.raises((TypeError, ValueError)):
        validate_profile(source)


def test_deterministic_snapshot_and_mutation(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(preset().source, encoding="utf-8")
    plan = resolve(load_profile(path))
    path.write_text("invalid", encoding="utf-8")
    assert plan == resolve(preset())
    assert len(plan.slots) == 6
    altered = plan.wire()
    altered["recipe"] = {}
    with pytest.raises(ValueError):
        validate_plan(altered)


def test_dataset_reuse_and_held_out() -> None:
    x, y = generate(42, 0, 256)
    short_x, short_y = generate(42, 0, 128)
    held_x, held_y = generate(42, 3, 128)
    assert np.array_equal(x[:128], short_x)
    assert np.array_equal(y[:128], short_y)
    assert digest(x) == digest(generate(42, 0, 256)[0])
    assert digest(short_x) != digest(held_x)
    assert int(np.count_nonzero(held_y)) == 64
    assert x.dtype == np.dtype("float32") and not x.flags.writeable


def test_outcomes_preserve_interrupted_and_unstarted(tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    plan = resolve(preset())
    prepare(plan, folder)
    persist(folder, 0, plan.slots[0], "error", "fixture failure", {})
    save_result_json({"slot": plan.slots[1]}, folder / "start-1.json")
    statuses = [row["status"] for row in outcomes(folder)]
    assert statuses == ["error", "interrupted", "not_run", "not_run", "not_run", "not_run"]
    summary = export(folder, tmp_path / "reports")
    assert "No committed outcome" in (tmp_path / "reports/report.md").read_text(encoding="utf-8")
    assert summary["context"] is None
    with pytest.raises(FileExistsError):
        export(folder, tmp_path / "reports")


def test_statistics_levels() -> None:
    values = statistic([1.0, 2.0, 3.0], ["a", "b", "c"])
    assert values["mean"] == 2.0 and values["sample_sd"] == 1.0
    assert statistic([1.0], ["a"])["sample_sd"] is None
    assert statistic([], [])["mean"] is None


def test_tampered_success_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    plan = resolve(preset())
    prepare(plan, folder)
    persist(folder, 0, plan.slots[0], "ok", None, {})
    with pytest.raises(ValueError, match="successful trial"):
        summarize(folder)


def test_real_cli_paths_status_and_optional_import(tmp_path: Path) -> None:
    profile = tmp_path / "profile with spaces.json"
    prefix = [sys.executable, "-m", "hardware_benchmark"]

    def invoke(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(prefix + args, text=True, capture_output=True, check=False)

    exported = invoke(["cnn-profile", "export-preset", "--output", str(profile)])
    assert exported.returncode == 0
    assert isinstance(json.loads(exported.stdout), dict)
    collision = invoke(["cnn-profile", "export-preset", "--output", str(profile)])
    assert collision.returncode == 2 and collision.stderr
    preview = invoke(["cnn-experiment", "preview", str(profile)])
    assert preview.returncode == 0
    assert validate_plan(json.loads(preview.stdout)) == resolve(load_profile(profile))
    profile.write_text('{"unknown":true}', encoding="utf-8")
    invalid = invoke(["cnn-profile", "validate", str(profile)])
    assert invalid.returncode == 2 and invalid.stderr
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import hardware_benchmark.cli; import hardware_benchmark.reports.torch_report; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr


def test_checkpoint_retries_transient_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hardware_benchmark.experiments import torch_execution

    original = torch_execution.os.replace
    calls = 0

    def locked_once(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise PermissionError("simulated Windows sharing lock")
        original(source, destination)

    monkeypatch.setattr(torch_execution.os, "replace", locked_once)

    def no_sleep(seconds: float) -> None:
        pass

    monkeypatch.setattr(torch_execution, "sleep", no_sleep)
    target = tmp_path / "checkpoint.json"
    torch_execution.atomic({"epoch": 2}, target)
    assert calls == 2
    assert json.loads(target.read_text()) == {"epoch": 2}


def test_aggregation_counts_trials_not_prediction_samples(tmp_path: Path) -> None:
    from hardware_benchmark.reports.rf_validation import items, obj

    folder = tmp_path / "fixture"
    plan = resolve(preset())
    prepare(plan, folder)
    for index, duration in ((0, 1.0), (2, 3.0)):
        observations: dict[str, object] = {
            "epochs": [
                {"epoch": e, "seconds": duration, "steps": 4, "status": "ok"} for e in range(100)
            ],
            "completed_steps": 400,
            "initial_training_quality": {"loss": 1.0, "accuracy": 0.5},
            "initial_held_out_quality": {"loss": 1.0, "accuracy": 0.5},
            "final_training_quality": {"loss": 0.5, "accuracy": 1.0},
            "final_held_out_quality": {"loss": 0.5, "accuracy": 1.0},
            "prediction_seconds": [1.0, 2.0, 9.0, 10.0, 20.0],
            "quality_pass": True,
        }
        persist(folder, index, plan.slots[index], "ok", None, observations)
    summary = summarize(folder)
    group = obj(items(summary["groups"])[0])
    assert obj(group["training_seconds"])["mean"] == 200.0
    assert obj(group["training_seconds"])["n"] == 2
    assert obj(group["prediction_trial_median_seconds"])["mean"] == 9.0
    assert obj(group["prediction_trial_median_seconds"])["n"] == 2
    assert obj(summary["coverage"])["not_run"] == 4
