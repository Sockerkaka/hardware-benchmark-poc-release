"""Lifecycle and quality tests use controlled outputs, not timing thresholds."""

import numpy as np
import pytest
from numpy.typing import NDArray

from hardware_benchmark.benchmarks import random_forest as workload
from hardware_benchmark.benchmarks.ml_runtime import PARAMETERS, load_factory
from hardware_benchmark.benchmarks.random_forest import (
    InvalidResult,
    check_probabilities,
    metrics,
    run_trial,
)
from hardware_benchmark.datasets.random_forest import Features, Labels, create_pools
from hardware_benchmark.reports.rf_validation import items, obj, validate_trial
from tests.support.random_forest import FakeForest, context, trial


def test_success_retains_all_stages_and_one_fit_six_calls() -> None:
    model = FakeForest(**PARAMETERS)

    def factory(**kwargs: object) -> FakeForest:
        return model

    report = run_trial(create_pools(), 1024, factory, "simulated", context())
    validate_trial(report)
    assert report["status"] == "ok"
    assert model.fit_calls == 1 and model.calls == 6
    assert obj(report["quality"])["accuracy"] == 1
    stages = obj(report["stages"])
    assert len(items(obj(stages["training"])["samples_seconds"])) == 1
    assert len(items(obj(stages["prediction"])["samples_seconds"])) == 5


@pytest.mark.parametrize("failure", ["invalid", "memory", "interrupt", "bug"])
def test_late_failures_preserve_fit(failure: str) -> None:
    class Broken(FakeForest):
        def predict_proba(self, x: Features) -> NDArray[np.float64]:
            if failure == "memory":
                raise MemoryError("simulated")
            if failure == "interrupt":
                raise KeyboardInterrupt
            if failure == "bug":
                raise ValueError("programming bug")
            return np.zeros((len(x), 2), dtype=np.float64)

    if failure == "bug":
        with pytest.raises(ValueError, match="programming bug"):
            run_trial(create_pools(), 1024, Broken, "simulated", context())
        return
    report = run_trial(create_pools(), 1024, Broken, "simulated", context())
    validate_trial(report)
    assert (
        report["status"]
        == {"invalid": "invalid_result", "memory": "error", "interrupt": "interrupted"}[failure]
    )
    assert "training" in obj(report["stages"])
    assert "prediction" not in obj(report["stages"])
    assert report["quality"] is None


def test_partial_prediction_samples_retained() -> None:
    class Broken(FakeForest):
        def predict_proba(self, x: Features) -> NDArray[np.float64]:
            if self.calls == 3:
                raise MemoryError("simulated")
            return super().predict_proba(x)

    report = run_trial(create_pools(), 1024, Broken, "simulated", context())
    validate_trial(report)
    assert report["validated_outputs"] == 3
    assert report["quality"] is None


def test_low_accuracy_is_valid_with_warning() -> None:
    class Poor(FakeForest):
        def predict_proba(self, x: Features) -> NDArray[np.float64]:
            return super().predict_proba(x)[:, ::-1].copy()

    report = run_trial(create_pools(), 1024, Poor, "simulated", context())
    validate_trial(report)
    assert report["status"] == "ok" and report["warnings"]
    assert obj(report["quality"])["accuracy"] == 0


@pytest.mark.parametrize(
    "output",
    [
        [[np.nan, 0]],
        [[-0.1, 1.1]],
        [[0.3, 0.3]],
        [[1, 0, 0]],
    ],
)
def test_invalid_probability_outputs(output: list[list[float]]) -> None:
    with pytest.raises(InvalidResult):
        check_probabilities(np.array(output, dtype=np.float64), 1)


def test_repeat_disagreement_rejected() -> None:
    with pytest.raises(InvalidResult, match="disagree"):
        check_probabilities(np.array([[0.5, 0.5]]), 1, np.array([[0.6, 0.4]]))


def test_metrics_ties_and_training_only_baseline() -> None:
    truth: Labels = np.array([0, 1, 1], dtype=np.uint8)
    train: Labels = np.array([0, 1], dtype=np.uint8)
    result = metrics(np.array([[0.5, 0.5], [0.1, 0.9], [1, 0]]), truth, train)
    assert result["confusion"] == [[1, 0], [1, 1]]
    assert result["baseline_class"] == 0 and result["baseline_correct"] == 1
    assert result["correct"] == 2


@pytest.mark.ml
def test_real_small_forest_fit() -> None:
    pytest.importorskip("sklearn")
    model = load_factory()(**PARAMETERS)
    pools = create_pools()
    model.fit(pools.train_x[:64].copy(), pools.train_y[:64].copy())
    output = model.predict_proba(pools.evaluation_x[:16])
    check_probabilities(output, 16)
    assert len(model.estimators_) == 32


def test_fixture_is_explicitly_simulated() -> None:
    assert obj(trial()["context"])["provenance"] == "simulated"


def test_changed_resolved_parameters_are_retained_as_invalid() -> None:
    class Changed(FakeForest):
        def get_params(self, deep: bool = True) -> dict[str, object]:
            return {**super().get_params(deep), "n_jobs": 2}

    report = run_trial(create_pools(), 1024, Changed, "simulated", context())
    validate_trial(report)
    assert report["status"] == "invalid_result"
    assert "training" not in obj(report["stages"])


def test_invalid_structure_retains_fit_but_no_prediction() -> None:
    class Changed(FakeForest):
        def fit(self, x: Features, y: Labels) -> object:
            self.classes_ = np.array([0, 2], dtype=np.uint8)
            return self

    report = run_trial(create_pools(), 1024, Changed, "simulated", context())
    validate_trial(report)
    assert report["status"] == "invalid_result"
    assert "training" in obj(report["stages"])
    assert "prediction" not in obj(report["stages"])


def test_clock_boundaries_exclude_validation_and_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    active = False
    tick = 0

    def clock() -> float:
        nonlocal active, tick
        active = not active
        tick += 1
        return float(tick)

    class Observed(FakeForest):
        def fit(self, x: Features, y: Labels) -> object:
            assert active
            return super().fit(x, y)

        def predict_proba(self, x: Features) -> NDArray[np.float64]:
            assert active == (self.calls > 0)
            return super().predict_proba(x)

    def factory(**kwargs: object) -> Observed:
        assert active
        return Observed(**kwargs)

    original_check = workload.check_probabilities

    def check(
        output: NDArray[np.float64], rows: int, reference: NDArray[np.float64] | None = None
    ) -> None:
        assert not active
        original_check(output, rows, reference)

    monkeypatch.setattr(workload, "perf_counter", clock)
    monkeypatch.setattr(workload, "check_probabilities", check)
    report = run_trial(create_pools(), 1024, factory, "simulated", context())
    validate_trial(report)
    assert not active and tick == 18
    for stage in obj(report["stages"]).values():
        assert all(sample == 1 for sample in items(obj(stage)["samples_seconds"]))


@pytest.mark.ml
def test_real_lifecycle_matches_direct_api() -> None:
    pytest.importorskip("sklearn")
    pools = create_pools()
    report = run_trial(pools, 1024, load_factory(), "test-direct-parity", context())
    validate_trial(report)
    direct = load_factory()(**PARAMETERS)
    direct.fit(pools.train_x[:1024].copy(), pools.train_y[:1024].copy())
    probabilities = direct.predict_proba(pools.evaluation_x)
    assert report["quality"] == metrics(probabilities, pools.evaluation_y, pools.train_y[:1024])
    from hardware_benchmark.datasets.random_forest import fingerprint

    assert report["output_sha256"] == fingerprint(probabilities)
