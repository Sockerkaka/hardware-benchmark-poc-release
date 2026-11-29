"""Frozen rf-linear-labels-v1 dataset; generation never imports an ML backend."""

import hashlib
import json
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

SIZES = (1024, 4096, 16384)
FEATURES = 16
EVALUATION_ROWS = 2048
BUDGET = 16 * 1024 * 1024
RECIPE = "rf-linear-labels-v1"
POLICY = "rf-training-size-v1"
WORKLOAD = "sklearn_random_forest_classifier:1.0"
type Features = NDArray[np.float32]
type Labels = NDArray[np.uint8]


class InvalidData(ValueError):
    """Materialized data violates the fixed recipe."""


def fingerprint(array: Features | Labels | NDArray[np.float64]) -> str:
    """SHA256 compact sorted ASCII JSON header + LF + little-endian C bytes."""
    canonical = array.astype(array.dtype.newbyteorder("<"), copy=False)
    header = json.dumps(
        {"dtype": canonical.dtype.str, "shape": list(array.shape), "order": "C"},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(header + b"\n" + canonical.tobytes(order="C")).hexdigest()


def labels_for(x: Features) -> Labels:
    score = x[:, 0].astype(np.float64)
    score += 0.5 * x[:, 1].astype(np.float64)
    score -= 0.25 * x[:, 2].astype(np.float64)
    score += 0.125 * x[:, 3].astype(np.float64)
    return (score > 0).astype(np.uint8)


def generate(rows: int, seed: int) -> tuple[Features, Labels]:
    x = np.random.Generator(np.random.PCG64(seed)).random((rows, FEATURES), dtype=np.float32)
    x *= np.float32(2)
    x -= np.float32(1)
    return x, labels_for(x)


def describe(x: Features, y: Labels, seed: int) -> dict[str, object]:
    if x.ndim != 2 or x.shape[1] != FEATURES or y.shape != (x.shape[0],):
        raise InvalidData("Feature/target shape mismatch")
    if x.dtype != np.float32 or y.dtype != np.uint8 or not x.flags.c_contiguous:
        raise InvalidData("Expected contiguous float32 features and uint8 targets")
    if not np.isfinite(x).all() or not np.array_equal(y, labels_for(x)):
        raise InvalidData("Nonfinite features or labels disagree with recipe")
    counts = [int(np.count_nonzero(y == label)) for label in (0, 1)]
    if min(counts) == 0 or sum(counts) != len(y):
        raise InvalidData("Both binary classes must be present")
    return {
        "recipe": RECIPE,
        "rng": "PCG64",
        "seed": seed,
        "numpy": np.__version__,
        "rows": len(y),
        "features": FEATURES,
        "x_dtype": "<f4",
        "y_dtype": "|u1",
        "layout": "C",
        "x_sha256": fingerprint(x),
        "y_sha256": fingerprint(y),
        "class_counts": counts,
    }


def managed_bytes() -> dict[str, int]:
    """Conservative simultaneous array allowance; excludes estimator/runtime memory.

    Overlap checking uses sorted row views, not a Python set of boxed rows.
    Scratch allowance covers float64 label arithmetic, masks, hash serialization,
    sorting copies, prediction reference/current outputs and metric intermediates.
    """
    return {
        "master_and_evaluation": (16384 + 2048) * 65,
        "prepared_training": 16384 * 65,
        "validation_hash_sort_and_output_scratch": 4 * 1024 * 1024,
    }


@dataclass(frozen=True)
class Pools:
    train_x: Features
    train_y: Labels
    evaluation_x: Features
    evaluation_y: Labels
    generation_seconds: float


def verify_split(train: Features, evaluation: Features) -> None:
    row_type = np.dtype((np.void, FEATURES * 4))
    if np.intersect1d(train.view(row_type), evaluation.view(row_type)).size:
        raise InvalidData("Training/evaluation row overlap")


def create_pools() -> Pools:
    if sum(managed_bytes().values()) > BUDGET:
        raise InvalidData("Managed-array estimate exceeds budget")
    start = perf_counter()
    train_x, train_y = generate(16384, 42)
    evaluation_x, evaluation_y = generate(EVALUATION_ROWS, 43)
    duration = perf_counter() - start
    verify_split(train_x, evaluation_x)
    describe(evaluation_x, evaluation_y, 43)
    for rows in SIZES:
        describe(train_x[:rows], train_y[:rows], 42)
    for array in (train_x, train_y, evaluation_x, evaluation_y):
        array.flags.writeable = False
    return Pools(train_x, train_y, evaluation_x, evaluation_y, duration)
