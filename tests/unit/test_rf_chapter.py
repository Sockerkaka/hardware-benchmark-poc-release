"""RF chapter mapping preserves family evidence and comparison groups."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from hardware_benchmark.experiments.rf_profiles import read_json
from hardware_benchmark.reports.rf_chapter import read_rf_chapter
from hardware_benchmark.reports.rf_validation import obj
from tests.unit.test_rf_experiment_reports import replace_trial
from tests.unit.test_rf_experiment_reports import saved as saved


def snapshot(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_closed_complete_evidence_is_read_only(saved: Path) -> None:
    before = snapshot(saved)
    chapter = read_rf_chapter(saved)
    assert snapshot(saved) == before
    assert chapter.settings.requested_device == "cpu"
    assert chapter.settings.features == 16 and chapter.settings.trees == 32
    assert chapter.settings.held_out_size == 2048
    assert len(chapter.trials) == 6 and all(t.status == "ok" for t in chapter.trials)
    case = next(c for c in chapter.cases if c.training_rows == 1024)
    assert case.planned_for_size == case.included_trials == 3
    assert case.training.mean == 3.0 and case.training.sample_sd == 2.0
    assert case.prediction.mean == pytest.approx(0.09)
    assert len(case.training.trial_ids) == 3
    assert chapter.trials[0].training is not None
    assert chapter.trials[0].training.value == 1.0
    assert chapter.trials[0].prediction is not None
    assert chapter.trials[0].prediction.value == pytest.approx(0.03)


def test_corrupt_trial_is_visible_and_other_trials_survive(saved: Path) -> None:
    (saved / "trial-2.json").write_text("{}", encoding="utf-8")
    chapter = read_rf_chapter(saved)
    damaged = chapter.trials[1]
    assert damaged.status == "invalid_report" and not damaged.included
    assert damaged.reason and damaged.training is None
    assert sum(c.included_trials for c in chapter.cases) == 5


def test_interrupted_and_not_started_stay_visible(saved: Path) -> None:
    (saved / "manifest.json").unlink()
    for index in range(2, 7):
        (saved / f"trial-{index}.json.commit").unlink()
        (saved / f"trial-{index}.json").unlink()
        if index > 2:
            (saved / f"start-{index}.json").unlink()
    chapter = read_rf_chapter(saved)
    assert [t.status for t in chapter.trials] == ["ok", "interrupted"] + ["not_run"] * 4
    case = next(c for c in chapter.cases if c.training_rows == 4096)
    assert case.group_id is None and (case.included_trials, case.planned_for_size) == (0, 3)
    assert case.training.mean is None and case.training.sample_sd is None
    assert chapter.trials[1].training is None
    assert chapter.warnings


def test_missing_dataset_identity_excludes_observations(saved: Path) -> None:
    (saved / "datasets.json").unlink()
    chapter = read_rf_chapter(saved)
    assert not chapter.dataset_metadata_available
    assert all(t.status == "invalid_report" and not t.included for t in chapter.trials)
    assert len(chapter.cases) == 2
    assert all(c.included_trials == 0 and c.training.mean is None for c in chapter.cases)
    assert any("Dataset preparation" in warning for warning in chapter.warnings)


def test_condition_groups_remain_separate_with_size_wide_denominator(saved: Path) -> None:
    trial = obj(read_json(saved / "trial-3.json"))
    versions = obj(obj(obj(trial["legacy_measurement"])["context"])["runtime"])
    obj(versions["versions"])["python"] = "different-recorded-runtime"
    replace_trial(saved, 3, trial)
    chapter = read_rf_chapter(saved)
    cases = [c for c in chapter.cases if c.training_rows == 1024]
    assert len(cases) == 2
    assert all(c.planned_for_size == 3 for c in cases)
    assert {c.included_trials for c in cases} == {1, 2}
    assert len({c.group_id for c in cases}) == 2
    assert next(c for c in cases if c.included_trials == 1).training.sample_sd is None
    assert len(chapter.groups) == 2 and chapter.trials[2].warnings
    assert {dict(g.runtime_versions)["python"] for g in chapter.groups} >= {
        "different-recorded-runtime"
    }
    assert all(g.provenance == "simulated" for g in chapter.groups)


def test_invalid_required_plan_rejected(saved: Path) -> None:
    plan = obj(read_json(saved / "plan.json"))
    plan["version"] = "invalid"
    (saved / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValueError):
        read_rf_chapter(saved)


def test_below_baseline_is_valid_included_with_warning(saved: Path) -> None:
    trial = obj(read_json(saved / "trial-1.json"))
    measurement = obj(trial["legacy_measurement"])
    quality = obj(measurement["quality"])
    matrix = [list(cast(list[int], row)) for row in cast(list[object], quality["confusion"])]
    quality.update(
        correct=0,
        accuracy=0.0,
        confusion=[[0, sum(matrix[0])], [sum(matrix[1]), 0]],
        accuracy_delta=-float(str(quality["baseline_accuracy"])),
    )
    measurement["warnings"] = ["Accuracy did not exceed the training-majority baseline."]
    replace_trial(saved, 1, trial)
    chapter = read_rf_chapter(saved)
    first = chapter.trials[0]
    assert first.status == "ok" and first.included and first.warnings
    assert first.accuracy_delta is not None and first.accuracy_delta.value < 0


def test_reader_does_not_import_optional_ml_runtimes(saved: Path) -> None:
    probe = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('torch', 'sklearn', 'scipy', 'hardware_benchmark.experiments.rf_execution')):
            raise AssertionError('offline reader imported '+fullname)
sys.meta_path.insert(0, Block())
from pathlib import Path
from hardware_benchmark.reports.rf_chapter import read_rf_chapter
read_rf_chapter(Path(sys.argv[1]))
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, str(saved)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
