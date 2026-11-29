"""Lazy, narrow typed boundary around the optional scikit-learn runtime."""

import importlib
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from .. import __version__
from ..datasets.random_forest import Features, Labels

PINS = {"scikit-learn": "1.9.1", "scipy": "1.18.1", "joblib": "1.6.0", "threadpoolctl": "3.7.0"}
PARAMETERS: dict[str, object] = {
    "n_estimators": 32,
    "criterion": "gini",
    "max_depth": 8,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "min_weight_fraction_leaf": 0.0,
    "max_features": "sqrt",
    "max_leaf_nodes": None,
    "min_impurity_decrease": 0.0,
    "bootstrap": True,
    "oob_score": False,
    "n_jobs": 1,
    "random_state": 314159,
    "verbose": 0,
    "warm_start": False,
    "class_weight": None,
    "ccp_alpha": 0.0,
    "max_samples": None,
    "monotonic_cst": None,
}


class RuntimeUnavailable(RuntimeError):
    """Optional supported binary runtime could not be loaded."""


class TreeStructure(Protocol):
    node_count: int
    max_depth: int


class Tree(Protocol):
    tree_: TreeStructure


class Forest(Protocol):
    classes_: NDArray[np.uint8]
    estimators_: list[Tree]

    def fit(self, x: Features, y: Labels) -> object: ...
    def predict_proba(self, x: Features) -> NDArray[np.float64]: ...
    def get_params(self, deep: bool = True) -> dict[str, object]: ...


class Factory(Protocol):
    def __call__(self, **kwargs: object) -> Forest: ...


def load_factory() -> Factory:
    try:
        for package, expected in PINS.items():
            if version(package) != expected:
                raise RuntimeUnavailable(
                    f"{package} requires {expected}; install hardware-benchmark[ml]"
                )
        module = importlib.import_module("sklearn.ensemble")
    except (ImportError, OSError, PackageNotFoundError) as error:
        raise RuntimeUnavailable(f"Install hardware-benchmark[ml]: {error}") from error
    return cast(Factory, module.RandomForestClassifier)


def runtime_metadata() -> dict[str, object]:
    versions: dict[str, object] = {
        "application": __version__,
        "python": platform.python_version(),
        "interpreter": platform.python_compiler(),
        "architecture": platform.machine(),
        "numpy": np.__version__,
    }
    for package in (*PINS, "narwhals", "cloudpickle"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {
        "versions": versions,
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "threadpools": None,
    }


def threadpools() -> object:
    module = importlib.import_module("threadpoolctl")
    return cast(object, module.threadpool_info())
