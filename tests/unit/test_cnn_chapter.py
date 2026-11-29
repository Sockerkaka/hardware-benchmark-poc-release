"""CNN chapter mapping uses closed saved evidence, never the ML runtime."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from hardware_benchmark.experiments.torch_cnn_profiles import preset, resolve
from hardware_benchmark.experiments.torch_execution import persist, prepare
from hardware_benchmark.reports.cnn_chapter import read_cnn_chapter
from hardware_benchmark.storage import save_result_json


def _observations(seconds: float, passed: bool = True, size: int = 128) -> dict[str, object]:
    return {
        "epochs": [
            {"epoch": index, "seconds": seconds, "steps": size // 32, "status": "ok"}
            for index in range(100)
        ],
        "completed_steps": 100 * size // 32,
        "initial_training_quality": {"loss": 1.0, "accuracy": 0.5},
        "initial_held_out_quality": {"loss": 1.0, "accuracy": 0.5},
        "final_training_quality": {"loss": 0.5, "accuracy": 1.0},
        "final_held_out_quality": {"loss": 0.5, "accuracy": 1.0 if passed else 0.5},
        "prediction_seconds": [1.0, 2.0, 9.0, 10.0, 20.0],
        "quality_pass": passed,
    }


def _snapshot(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_completed_partial_and_low_quality_are_separate(tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    plan = resolve(preset())
    prepare(plan, folder)
    persist(folder, 0, plan.slots[0], "ok", None, _observations(1.0))
    persist(folder, 2, plan.slots[2], "ok", None, _observations(3.0, passed=False))
    persist(folder, 1, plan.slots[1], "unavailable", "runtime unavailable", {})
    save_result_json({"slot": plan.slots[3]}, folder / "start-3.json")
    save_result_json(
        {
            "epochs": [{"epoch": 0, "seconds": 2.0, "steps": 1, "status": "cancelled"}],
            "completed_steps": 1,
        },
        folder / "checkpoint-3.json",
    )
    before = _snapshot(folder)
    chapter = read_cnn_chapter(folder)
    assert _snapshot(folder) == before
    assert chapter.settings.image_shape == (1, 16, 16)
    assert chapter.settings.epochs == 100
    assert chapter.settings.requested_device == "cpu"
    assert chapter.declared_session_id is not None
    assert not chapter.context_available and not chapter.dataset_metadata_available
    assert [trial.status for trial in chapter.trials] == [
        "ok",
        "unavailable",
        "ok",
        "interrupted",
        "not_run",
        "not_run",
    ]
    assert chapter.trials[1].reason == "runtime unavailable"
    assert chapter.trials[3].completed_steps == 1
    assert chapter.trials[3].training is None
    assert chapter.trials[2].quality_pass is False
    case = chapter.cases[0]
    assert (case.completed, case.planned) == (2, 3)
    assert case.training.mean == 200.0 and case.training.unit == "s"
    assert case.prediction.mean == 9.0 and case.prediction.n == 2
    assert len(case.prediction.trial_ids) == 2
    assert case.training.sample_sd is not None
    assert chapter.cases[1].completed == 0
    assert chapter.cases[1].training.mean is None
    assert chapter.cases[1].training.sample_sd is None


def test_single_complete_trial_has_no_sample_deviation(tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    plan = resolve(preset())
    prepare(plan, folder)
    persist(folder, 0, plan.slots[0], "ok", None, _observations(1.0))
    chapter = read_cnn_chapter(folder)
    assert chapter.cases[0].training.n == 1
    assert chapter.cases[0].training.sample_sd is None
    assert chapter.trials[0].training is not None
    assert chapter.trials[0].training.value == 100.0
    assert chapter.trials[0].prediction is not None
    assert chapter.trials[0].prediction.value == 9.0


def test_all_unavailable_retains_reasons_and_no_numeric_summary(tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    plan = resolve(preset())
    prepare(plan, folder)
    for index, slot in enumerate(plan.slots):
        persist(folder, index, slot, "unavailable", "runtime unavailable", {})
    chapter = read_cnn_chapter(folder)
    assert all(trial.reason == "runtime unavailable" for trial in chapter.trials)
    assert all(case.completed == 0 and case.training.mean is None for case in chapter.cases)


def test_all_planned_slots_complete(tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    plan = resolve(preset())
    prepare(plan, folder)
    for index, slot in enumerate(plan.slots):
        size = slot["size"]
        assert isinstance(size, int)
        persist(folder, index, slot, "ok", None, _observations(1.0, size=size))
    chapter = read_cnn_chapter(folder)
    assert all(trial.status == "ok" for trial in chapter.trials)
    assert [(case.completed, case.planned) for case in chapter.cases] == [(3, 3), (3, 3)]


@pytest.mark.parametrize("corruption", ["negative_epoch", "quality_gate", "prediction"])
def test_invalid_committed_measurements_reject_family(tmp_path: Path, corruption: str) -> None:
    folder = tmp_path / "evidence"
    plan = resolve(preset())
    prepare(plan, folder)
    observations = _observations(1.0)
    if corruption == "negative_epoch":
        observations["epochs"] = [
            {"epoch": index, "seconds": -1.0, "steps": 4, "status": "ok"} for index in range(100)
        ]
    elif corruption == "quality_gate":
        observations["quality_pass"] = False
    else:
        observations["prediction_seconds"] = [1.0, 2.0, -1.0, 10.0, 20.0]
    persist(folder, 0, plan.slots[0], "ok", None, observations)
    with pytest.raises(ValueError):
        read_cnn_chapter(folder)


def test_corrupt_commit_rejects_family_evidence(tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    plan = resolve(preset())
    prepare(plan, folder)
    persist(folder, 0, plan.slots[0], "ok", None, _observations(1.0))
    (folder / "trial-0.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="commit hash mismatch"):
        read_cnn_chapter(folder)


@pytest.mark.parametrize(
    "filename, contents",
    [
        ("context.json", "[]"),
        ("datasets.json", "[]"),
        ("context.json", "{"),
        ("context.json", "null"),
    ],
)
def test_malformed_present_metadata_is_not_treated_as_absent(
    tmp_path: Path, filename: str, contents: str
) -> None:
    folder = tmp_path / "evidence"
    prepare(resolve(preset()), folder)
    (folder / filename).write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError):
        read_cnn_chapter(folder)


def test_missing_id_unknown_invalid_declared_id_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "evidence"
    prepare(resolve(preset()), folder)
    session_path = folder / "session.json"
    session = json.loads(session_path.read_text(encoding="utf-8"))
    del session["session_id"]
    session_path.write_text(json.dumps(session), encoding="utf-8")
    assert read_cnn_chapter(folder).declared_session_id is None
    session["session_id"] = "made-up-id"
    session_path.write_text(json.dumps(session), encoding="utf-8")
    with pytest.raises(ValueError, match="session_id"):
        read_cnn_chapter(folder)


def test_reader_import_needs_no_optional_ml_runtime() -> None:
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import hardware_benchmark.reports.cnn_chapter; "
            "assert 'torch' not in sys.modules and 'sklearn' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr
