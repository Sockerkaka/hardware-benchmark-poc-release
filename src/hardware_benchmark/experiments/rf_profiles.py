"""Bounded RF user configuration and immutable, deterministic execution plans."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict
from uuid import uuid4

from ..benchmarks.ml_runtime import PINS
from ..datasets.random_forest import SIZES, managed_bytes
from ..reports.reader import check_json_depth, reject_constant, unique_object
from ..reports.rf_validation import fixed, items, obj, recipe, require
from ..reports.validation import enforce_value_limits, integer, record, text

PROFILE_BYTES = 64 * 1024
POLICY = "rf-configurable-size-repeat-v1"


class ProfileWire(TypedDict):
    format: Literal["rf_experiment_profile"]
    version: Literal["1.0"]
    name: str
    training_sizes: list[int]
    trials_per_size: int
    fixed_recipe: dict[str, object]


def canonical(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def identity(value: object) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def decode(source: str) -> object:
    check_json_depth(source)
    value: object = json.loads(
        source, object_pairs_hook=unique_object, parse_constant=reject_constant
    )
    enforce_value_limits(value)
    canonical(value)  # Reject overflow-to-infinity numeric literals too.
    return value


def read_json(path: Path, limit: int = 8 * 1024 * 1024) -> object:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit, str(path), f"exceeds {limit} byte import limit")
    return decode(raw.decode("utf-8", errors="strict"))


def fixed_recipe() -> dict[str, object]:
    """Explicit v1 configuration, including null estimator defaults."""
    return {
        "measurement": recipe(),
        "dtype": "float32",
        "layout": "C",
        "model": "RandomForestClassifier",
        "order": "serial-round-major",
        "policy": POLICY,
        "max_trials_per_size": 3,
        "max_slots": 9,
        "required_runtime": dict(PINS),
    }


@dataclass(frozen=True)
class RFProfile:
    """Canonical JSON freezes nested recipe settings, not just the outer object."""

    snapshot: str

    def wire(self) -> ProfileWire:
        value = obj(decode(self.snapshot))
        return {
            "format": "rf_experiment_profile",
            "version": "1.0",
            "name": text(value["name"], "name"),
            "training_sizes": [
                integer(n, "training_sizes") for n in items(value["training_sizes"])
            ],
            "trials_per_size": integer(value["trials_per_size"], "trials_per_size"),
            "fixed_recipe": obj(value["fixed_recipe"]),
        }


def validate_profile(value: object) -> RFProfile:
    enforce_value_limits(value)
    require(len(canonical(value).encode("utf-8")) <= PROFILE_BYTES, "$", "profile exceeds 64 KiB")
    data = record(
        value,
        "$",
        {"format", "version", "name", "training_sizes", "trials_per_size", "fixed_recipe"},
    )
    fixed(data["format"], "rf_experiment_profile", "format")
    fixed(data["version"], "1.0", "version")
    name = text(data["name"], "name", nonblank=True)
    require(len(name) <= 80, "name", "at most 80 characters")
    sizes = items(data["training_sizes"], "training_sizes")
    require(1 <= len(sizes) <= 3, "training_sizes", "select 1-3 unique sizes")
    checked = [integer(n, f"training_sizes[{i}]", 1) for i, n in enumerate(sizes)]
    require(all(n in SIZES for n in checked), "training_sizes", f"supported sizes: {SIZES}")
    require(len(set(checked)) == len(checked), "training_sizes", "duplicate sizes")
    repeats = integer(data["trials_per_size"], "trials_per_size", 1)
    require(repeats <= 3, "trials_per_size", "at most 3 independent trials per size (9 total)")
    fixed(data["fixed_recipe"], fixed_recipe(), "fixed_recipe")
    return RFProfile(canonical(data))


def create_profile(name: str, sizes: list[int], trials: int) -> RFProfile:
    return validate_profile(
        {
            "format": "rf_experiment_profile",
            "version": "1.0",
            "name": name,
            "training_sizes": sizes,
            "trials_per_size": trials,
            "fixed_recipe": fixed_recipe(),
        }
    )


def load_profile(path: Path) -> RFProfile:
    return validate_profile(read_json(path, PROFILE_BYTES))


def profile_directory() -> Path:
    return Path.home() / "HardwareBenchmark" / "Profiles"


def save_profile(profile: RFProfile, path: Path, *, replace: bool = False) -> None:
    checked = validate_profile(decode(profile.snapshot))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(checked.snapshot + "\n")
        return
    temporary = path.with_name(f".{path.name}.{uuid4()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(checked.snapshot + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class RFTrialSlot:
    index: int
    rows: int
    repetition: int
    case_key: str

    def wire(self) -> dict[str, object]:
        return {
            "index": self.index,
            "rows": self.rows,
            "repetition": self.repetition,
            "case_key": self.case_key,
        }


@dataclass(frozen=True)
class RFResolvedPlan:
    profile: RFProfile
    slots: tuple[RFTrialSlot, ...]
    semantic_sha256: str

    def wire(self) -> dict[str, object]:
        return {
            "format": "rf_experiment_plan",
            "version": "1.0",
            "profile": self.profile.wire(),
            "profile_sha256": identity(self.profile.wire()),
            "semantic_sha256": self.semantic_sha256,
            "slots": [slot.wire() for slot in self.slots],
            "capability": {
                "requested_target": "cpu",
                "required_runtime": dict(PINS),
                "status": "not_probed",
                "reason": "Runtime rechecked in worker",
            },
            "estimates": {
                "fits": len(self.slots),
                "prediction_calls": len(self.slots) * 5,
                "warmup_calls": len(self.slots),
                "managed_array_bytes": sum(managed_bytes().values()),
                "managed_array_budget": recipe()["managed_array_budget"],
                "process_memory_limit": None,
                "hard_timeout_seconds": None,
            },
        }


def resolve(profile: RFProfile) -> RFResolvedPlan:
    profile = validate_profile(decode(profile.snapshot))
    request = profile.wire()
    slots: list[RFTrialSlot] = []
    for repetition in range(1, request["trials_per_size"] + 1):
        for rows in sorted(request["training_sizes"]):
            case_key = identity({"rows": rows, "fixed_recipe": request["fixed_recipe"]})
            slots.append(RFTrialSlot(len(slots) + 1, rows, repetition, case_key))
    semantic = {"fixed_recipe": request["fixed_recipe"], "slots": [s.wire() for s in slots]}
    return RFResolvedPlan(profile, tuple(slots), identity(semantic))


def validate_plan(value: object) -> RFResolvedPlan:
    enforce_value_limits(value)
    data = obj(value)
    require("profile" in data, "profile", "missing source profile")
    plan = resolve(validate_profile(data["profile"]))
    fixed(data, plan.wire(), "plan")
    return plan
