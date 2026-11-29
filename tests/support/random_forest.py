"""Explicitly simulated models for lifecycle/failure tests, never native ML evidence."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from hardware_benchmark.benchmarks.ml_runtime import Tree, runtime_metadata
from hardware_benchmark.benchmarks.random_forest import run_trial
from hardware_benchmark.datasets.random_forest import Features, Labels, create_pools, labels_for
from hardware_benchmark.reports.rf_validation import recipe
from tests.support.run_reports import saved_report


@dataclass
class FakeStructure:
    node_count: int = 3
    max_depth: int = 1


@dataclass
class FakeTree:
    tree_: FakeStructure


class FakeForest:
    """Controlled rule predictor with a no-op fit; tests label it simulated."""

    def __init__(self, **kwargs: object) -> None:
        self.parameters = kwargs
        self.classes_: NDArray[np.uint8] = np.array([0, 1], dtype=np.uint8)
        self.estimators_: list[Tree] = [cast(Tree, FakeTree(FakeStructure())) for _ in range(32)]
        self.calls = 0
        self.fit_calls = 0

    def fit(self, x: Features, y: Labels) -> object:
        self.fit_calls += 1
        return self

    def get_params(self, deep: bool = True) -> dict[str, object]:
        return dict(self.parameters)

    def predict_proba(self, x: Features) -> NDArray[np.float64]:
        self.calls += 1
        labels = labels_for(x).astype(np.float64)
        return np.column_stack((1 - labels, labels))


def context() -> dict[str, object]:
    return {
        "host_label": "simulated",
        "source_revision": "fixture-v1",
        "source_hashes": {"fixture.py": "a" * 64},
        "provenance": "simulated",
        "hardware": saved_report()["hardware"],
        "runtime": runtime_metadata(),
        "recipe": recipe(),
    }


def trial() -> dict[str, object]:
    return run_trial(create_pools(), 1024, FakeForest, "simulated-comparison", context())
