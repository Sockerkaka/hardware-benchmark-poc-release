"""Reject malformed, contradictory or nonfinite RF evidence."""

from copy import deepcopy

import pytest

from hardware_benchmark.reports.rf_validation import validate_trial
from tests.support.random_forest import trial
from tests.support.run_reports import change


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("format", "unknown"),
        ("version", "2"),
        ("rows", True),
        ("rows", 2048),
        ("case_id", "train-4096"),
        ("status", "unknown"),
        ("reason", "failure"),
        ("finished_at", "yesterday"),
        ("finished_at", "2000-01-01T00:00:00+00:00"),
        ("context.provenance", "unknown"),
        ("context.source_hashes", {}),
        ("context.recipe.parameters.n_jobs", True),
        ("context.recipe.fits", 2),
        ("parameters.n_jobs", 2),
        ("parameters", None),
        ("structure.nodes", 16353),
        ("structure.max_depth", 9),
        ("structure.classes", [1, 0]),
        ("training.class_counts", [0, 1024]),
        ("training.x_sha256", "broken"),
        ("evaluation.rows", 1024),
        ("evaluation.seed", 42),
        ("quality.correct", 0),
        ("quality.accuracy", float("nan")),
        ("quality.accuracy_delta", 0),
        ("quality.confusion", [[2048, 0], [0, 0]]),
        ("quality.baseline_class", 2),
        ("validated_outputs", 5),
        ("stages.training.mean_seconds", -1),
        ("output_sha256", None),
        ("warnings", ["invented"]),
        ("stages", {}),
        ("phase", "training"),
    ],
)
def test_corruptions_rejected(path: str, value: object) -> None:
    report = trial()
    change(report, path, value)
    with pytest.raises((ValueError, TypeError)):
        validate_trial(report)


def test_validation_is_pure_and_exact() -> None:
    report = trial()
    before = deepcopy(report)
    assert validate_trial(report) == before
    assert report == before
    report["extra"] = 1
    with pytest.raises(ValueError, match="fields differ"):
        validate_trial(report)
