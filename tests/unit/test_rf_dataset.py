"""Recipe identities, split controls, labels and managed-memory bounds."""

import numpy as np
import pytest

from hardware_benchmark.datasets import random_forest as dataset_module
from hardware_benchmark.datasets.random_forest import (
    BUDGET,
    SIZES,
    InvalidData,
    create_pools,
    describe,
    fingerprint,
    labels_for,
    managed_bytes,
    verify_split,
)


def test_reproducible_nested_prefixes_and_readonly_evaluation() -> None:
    a, b = create_pools(), create_pools()
    assert fingerprint(a.train_x) == fingerprint(b.train_x)
    assert fingerprint(a.evaluation_x) == fingerprint(b.evaluation_x)
    assert fingerprint(a.train_x[:2048]) != fingerprint(a.evaluation_x)
    assert not a.evaluation_x.flags.writeable
    for rows in SIZES:
        x, y = a.train_x[:rows].copy(), a.train_y[:rows].copy()
        assert not np.shares_memory(x, a.train_x)
        assert describe(x, y, 42)["rows"] == rows
    assert sum(managed_bytes().values()) < BUDGET


def test_label_arithmetic_and_tie_rule() -> None:
    x = np.zeros((4, 16), dtype=np.float32)
    x[1, 0] = 1
    x[2, 0] = -1
    x[3, :4] = [0, 0.5, 1, 0]
    assert labels_for(x).tolist() == [0, 1, 0, 0]


def test_overlap_rejected() -> None:
    pools = create_pools()
    with pytest.raises(InvalidData, match="overlap"):
        verify_split(pools.train_x, pools.train_x[:2])


@pytest.mark.parametrize("damage", ["nan", "label", "one_class", "shape", "dtype"])
def test_bad_inputs_rejected(damage: str) -> None:
    pools = create_pools()
    x, y = pools.train_x[:1024].copy(), pools.train_y[:1024].copy()
    if damage == "nan":
        x[0, 0] = np.nan
    elif damage == "label":
        y[0] = 2
    elif damage == "one_class":
        x[:] = 0
        y[:] = 0
    elif damage == "shape":
        x = x[:, :8].copy()
    else:
        x = np.asfortranarray(x)
    with pytest.raises(InvalidData):
        describe(x, y, 42)


def test_hash_includes_shape_dtype_and_content() -> None:
    x = np.zeros((2, 16), dtype=np.float32)
    assert fingerprint(x) != fingerprint(x.reshape(4, 8))
    before = fingerprint(x)
    x[0, 0] = 1
    assert fingerprint(x) != before


def test_budget_rejected_before_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(rows: int, seed: int) -> None:
        raise AssertionError("generation must not start")

    monkeypatch.setattr(dataset_module, "BUDGET", 1)
    monkeypatch.setattr(dataset_module, "generate", unexpected)
    with pytest.raises(InvalidData, match="budget"):
        create_pools()
