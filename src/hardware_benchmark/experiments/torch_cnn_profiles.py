"""Strict immutable configuration for the optional CPU CNN revision two."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ..reports.rf_validation import fixed, items, obj, require
from ..reports.validation import integer, text
from .rf_profiles import canonical, decode, identity

WORKLOAD = "torch-tiny-lines-sgd-cpu-2"
DATASET = "synthetic-lines-f32-2"


def recipe() -> dict[str, object]:
    return {
        "workload": WORKLOAD,
        "dataset": DATASET,
        "device": "cpu",
        "dtype": "float32",
        "shape": [1, 16, 16],
        "filters": 4,
        "kernel": 3,
        "parameters": 50,
        "optimizer": "SGD",
        "learning_rate": 0.1,
        "momentum": 0,
        "weight_decay": 0,
        "epochs": 100,
        "batch_size": 32,
        "held_out_size": 128,
        "held_out_split": 3,
        "training_split": 0,
        "intraop_threads": 1,
        "interop_threads": 1,
        "warmup_steps": 1,
        "prediction_warmups": 1,
        "prediction_samples": 5,
        "runtime": "torch==2.14.1+cpu",
        "numpy": "2.5.4",
        "timing": "epoch-loop-sum-v1",
        "deterministic_algorithms": True,
    }


@dataclass(frozen=True)
class TorchCnnProfile:
    source: str

    def wire(self) -> dict[str, object]:
        return obj(decode(self.source))


@dataclass(frozen=True)
class TorchCnnPlan:
    snapshot: str

    def wire(self) -> dict[str, object]:
        return obj(decode(self.snapshot))

    @property
    def slots(self) -> list[dict[str, object]]:
        return [obj(slot) for slot in items(self.wire()["slots"])]


def validate_profile(source: str) -> TorchCnnProfile:
    require(len(source.encode("utf-8")) <= 65536, "profile", "exceeds 64 KiB")
    value = obj(decode(source))
    expected = {
        "format",
        "question",
        "training_sizes",
        "trials_per_case",
        "dataset_seed",
        "model_seed",
    }
    require(set(value) == expected, "profile", f"requires exactly {sorted(expected)}")
    fixed(value["format"], "torch-cnn-profile-1", "format")
    question = text(value["question"], "question")
    require(1 <= len(question.strip()) <= 500, "question", "requires 1–500 characters")
    sizes = [integer(n, "training_sizes") for n in items(value["training_sizes"])]
    require(
        bool(sizes) and len(sizes) <= 2 and len(set(sizes)) == len(sizes),
        "training_sizes",
        "select one or two unique sizes",
    )
    require(all(n in (128, 256) for n in sizes), "training_sizes", "supports 128 and 256 only")
    trials = integer(value["trials_per_case"], "trials_per_case")
    require(1 <= trials <= 3, "trials_per_case", "requires 1–3")
    for key in ("dataset_seed", "model_seed"):
        seed = integer(value[key], key)
        require(0 <= seed <= 2147483647, key, "requires 0–2147483647")
    return TorchCnnProfile(source)


def preset() -> TorchCnnProfile:
    return validate_profile(
        canonical(
            {
                "format": "torch-cnn-profile-1",
                "question": "How does training size affect this synthetic CPU CNN?",
                "training_sizes": [128, 256],
                "trials_per_case": 3,
                "dataset_seed": 42,
                "model_seed": 43,
            }
        )
    )


def load_profile(path: Path) -> TorchCnnProfile:
    with path.open("rb") as stream:
        raw = stream.read(65537)
    require(len(raw) <= 65536, "profile", "exceeds 64 KiB")
    return validate_profile(raw.decode("utf-8"))


def resolve(profile: TorchCnnProfile) -> TorchCnnPlan:
    checked = validate_profile(profile.source)
    value = checked.wire()
    slots: list[dict[str, object]] = []
    for trial in range(integer(value["trials_per_case"], "trials_per_case")):
        for size in items(value["training_sizes"]):
            n = integer(size, "training_size")
            slots.append(
                {
                    "trial_id": f"size-{n}-trial-{trial}",
                    "size": n,
                    "ordinal": trial,
                    "expected_steps": 100 * n // 32,
                }
            )
    body: dict[str, object] = {
        "format": "torch-cnn-plan-1",
        "source_profile": checked.source,
        "source_sha256": hashlib.sha256(checked.source.encode()).hexdigest(),
        "profile": value,
        "recipe": recipe(),
        "slots": slots,
    }
    body["identity"] = identity(body)
    return TorchCnnPlan(canonical(body))


def validate_plan(value: object) -> TorchCnnPlan:
    record = obj(value)
    source = text(record.get("source_profile"), "source_profile")
    expected = resolve(validate_profile(source))
    require(
        canonical(record) == expected.snapshot,
        "plan",
        "does not match its immutable resolved profile/recipe",
    )
    return expected
