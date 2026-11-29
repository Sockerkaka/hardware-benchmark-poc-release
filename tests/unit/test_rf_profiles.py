"""RF configuration tests: no measured execution."""

import json
from pathlib import Path

import pytest

from hardware_benchmark.experiments.rf_profiles import (
    PROFILE_BYTES,
    create_profile,
    load_profile,
    read_json,
    resolve,
    save_profile,
    validate_plan,
    validate_profile,
)


def test_resolution_snapshot_and_identities(tmp_path: Path) -> None:
    profile = create_profile("../../display only", [4096, 1024], 3)
    saved = tmp_path / "profile.json"
    save_profile(profile, saved)
    plan = resolve(load_profile(saved))
    assert [(s.rows, s.repetition) for s in plan.slots] == [
        (1024, 1),
        (4096, 1),
        (1024, 2),
        (4096, 2),
        (1024, 3),
        (4096, 3),
    ]
    assert validate_plan(plan.wire()) == plan
    assert (
        resolve(create_profile("renamed", [1024, 4096], 3)).semantic_sha256 == plan.semantic_sha256
    )
    save_profile(create_profile("edited", [16384], 1), saved, replace=True)
    assert len(plan.slots) == 6
    with pytest.raises(FileExistsError):
        save_profile(profile, saved)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", "2.0"),
        ("extra", 1),
        ("training_sizes", [1024, 1024]),
        ("training_sizes", [True]),
        ("training_sizes", [1024.0]),
        ("training_sizes", [1]),
        ("training_sizes", []),
        ("trials_per_size", True),
        ("trials_per_size", 4),
        ("trials_per_size", 0),
        ("trials_per_size", "3"),
        ("name", " "),
        ("name", "x" * 81),
    ],
)
def test_reject_profile(key: str, value: object) -> None:
    wire: dict[str, object] = dict(create_profile("test", [1024], 1).wire())
    wire[key] = value
    with pytest.raises((ValueError, TypeError)):
        validate_profile(wire)


@pytest.mark.parametrize(
    "source",
    [
        '{"a":1,"a":2}',
        '{"a":NaN}',
        '{"a":1e9999}',
        "[" * 33 + "]" * 33,
    ],
)
def test_bounded_decode(tmp_path: Path, source: str) -> None:
    path = tmp_path / "input.json"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)
    path.write_bytes(b"x" * (PROFILE_BYTES + 1))
    with pytest.raises(ValueError, match="byte import limit"):
        load_profile(path)
    path.write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        load_profile(path)


def test_fixed_recipe_and_plan_tampering() -> None:
    profile = create_profile("test", [1024], 1)
    wire = profile.wire()
    wire["fixed_recipe"]["dtype"] = "float64"
    with pytest.raises(ValueError, match="dtype"):
        validate_profile(wire)
    plan = resolve(profile).wire()
    plan["semantic_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="semantic_sha256"):
        validate_plan(plan)
    assert json.loads(profile.snapshot)["fixed_recipe"]["dtype"] == "float32"


def test_preview_does_not_execute(monkeypatch: pytest.MonkeyPatch) -> None:
    from hardware_benchmark.benchmarks import ml_runtime
    from hardware_benchmark.datasets import random_forest

    def forbidden() -> None:
        raise AssertionError("Preview attempted numerical work or a runtime import")

    monkeypatch.setattr(random_forest, "create_pools", forbidden)
    monkeypatch.setattr(ml_runtime, "load_factory", forbidden)
    plan = resolve(create_profile("offline", [1024, 4096], 3))
    assert plan.wire()["estimates"] == {
        "fits": 6,
        "prediction_calls": 30,
        "warmup_calls": 6,
        "managed_array_bytes": 6457344,
        "managed_array_budget": 16777216,
        "process_memory_limit": None,
        "hard_timeout_seconds": None,
    }
