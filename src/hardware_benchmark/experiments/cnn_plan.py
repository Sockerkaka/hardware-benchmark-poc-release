"""Versioned, bounded CPU CNN plans; validation performs no dataset allocation."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..benchmarks.cnn_config import FIELDS, Config
from ..reports.reader import check_json_depth, reject_constant, unique_object
from ..reports.validation import enforce_value_limits, integer, number, record, text

FORMAT = "cnn-plan-1"
WORKLOAD = "numpy-cnn-sgd-1"
AXES = FIELDS - {"seed", "model_seed"}


@dataclass(frozen=True)
class Case:
    name: str
    config: Config


@dataclass(frozen=True)
class Plan:
    question: str
    varied_axes: tuple[str, ...]
    trials: int
    cases: tuple[Case, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "format": FORMAT,
            "question": self.question,
            "varied_axes": list(self.varied_axes),
            "trials": self.trials,
            "cases": [{"name": case.name, "config": case.config.to_dict()} for case in self.cases],
        }


def bounded_int(value: object, path: str, lower: int, upper: int) -> int:
    result = integer(value, path)
    if not lower <= result <= upper:
        raise ValueError(f"{path}: must be in [{lower}, {upper}]")
    return result


def parse_config(value: object) -> Config:
    data = record(value, "config", FIELDS)
    limits = {
        "rows": (6, 32),
        "columns": (6, 32),
        "examples": (8, 256),
        "evaluation_examples": (8, 256),
        "seed": (0, 2**32 - 4),
        "model_seed": (0, 2**32 - 4),
        "epochs": (1, 30),
        "batch_size": (1, 64),
    }
    counts = {key: bounded_int(data[key], key, *bounds) for key, bounds in limits.items()}
    rate = number(data["learning_rate"], "learning_rate")
    if not 0 < rate <= 1:
        raise ValueError("learning_rate: must be finite and in (0, 1]")
    if counts["examples"] % 2 or counts["evaluation_examples"] % 2:
        raise ValueError("Example counts must be even for balanced classes")
    config = Config(**counts, learning_rate=float(rate))
    if estimates(config)["convolution_multiply_adds"] > 100_000_000:
        raise ValueError("Case exceeds the 100 million convolution work estimate")
    if estimates(config)["managed_bytes_estimate"] > 64 * 1024 * 1024:
        raise ValueError("Case exceeds the 64 MiB managed-array estimate")
    return config


def estimates(config: Config) -> dict[str, int]:
    pixels = config.rows * config.columns
    positions = (config.rows - 2) * (config.columns - 2)
    # Training forward/backward plus before/after quality and one inference warmup + 3 samples.
    images = 3 * config.epochs * config.examples + 2 * config.examples
    images += 6 * config.evaluation_examples
    return {
        "convolution_multiply_adds": images * positions * 4 * 9,
        "managed_bytes_estimate": 8
        * (
            (config.examples + config.evaluation_examples) * pixels * 4
            + config.batch_size * positions * 64
            + 1024
        ),
        "updates_per_trial": config.epochs
        * ((config.examples + config.batch_size - 1) // config.batch_size),
        "parameter_count": 50,
    }


def parse_plan(value: object) -> Plan:
    enforce_value_limits(value)
    data = record(value, "plan", {"format", "question", "varied_axes", "trials", "cases"})
    if data["format"] != FORMAT:
        raise ValueError("Unsupported CNN plan format")
    question = text(data["question"], "question", nonblank=True)
    if len(question) > 300:
        raise ValueError("question exceeds 300 characters")
    trials = bounded_int(data["trials"], "trials", 1, 3)
    raw_axes = data["varied_axes"]
    if not isinstance(raw_axes, list):
        raise TypeError("varied_axes must be an array")
    axes = tuple(text(axis, "varied_axes") for axis in cast(list[object], raw_axes))
    if len(set(axes)) != len(axes) or not set(axes) <= AXES:
        raise ValueError("Duplicate or unsupported varied_axes; seeds must remain fixed")
    raw_cases = data["cases"]
    if not isinstance(raw_cases, list):
        raise TypeError("cases must be an array")
    case_values = cast(list[object], raw_cases)
    if not 1 <= len(case_values) <= 4:
        raise ValueError("cases must contain 1 to 4 explicit cases")
    cases: list[Case] = []
    for raw in case_values:
        case = record(raw, "case", {"name", "config"})
        name = text(case["name"], "name")
        if re.fullmatch(r"[a-z][a-z0-9-]{0,39}", name) is None:
            raise ValueError("Case names must be lowercase ASCII letters/digits/hyphens")
        cases.append(Case(name, parse_config(case["config"])))
    if len({case.name for case in cases}) != len(cases):
        raise ValueError("Case names must be unique")
    baseline = cases[0].config.to_dict()
    changed = {
        key
        for case in cases
        for key, item in case.config.to_dict().items()
        if item != baseline[key]
    }
    if changed != set(axes):
        raise ValueError("varied_axes must exactly describe differences across cases")
    if (
        sum(estimates(case.config)["convolution_multiply_adds"] for case in cases) * trials
        > 200_000_000
    ):
        raise ValueError("Plan exceeds the 200 million convolution work estimate")
    return Plan(question, axes, trials, tuple(cases))


def read_json(path: Path) -> object:
    with path.open("rb") as source:
        raw = source.read(1_048_577)
    if len(raw) > 1_048_576:
        raise ValueError("CNN input exceeds 1 MiB")
    decoded = raw.decode("utf-8-sig")
    check_json_depth(decoded)
    value: object = json.loads(
        decoded, object_pairs_hook=unique_object, parse_constant=reject_constant
    )
    enforce_value_limits(value)
    return value


def identity(value: dict[str, object]) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def preview(plan: Plan) -> dict[str, object]:
    return {
        "plan": plan.to_dict(),
        "plan_sha256": identity(plan.to_dict()),
        "workload": WORKLOAD,
        "dataset_recipe": "lines-1",
        "target": "cpu",
        "dtype": "float64",
        "trial_count": len(plan.cases) * plan.trials,
        "cases": [{"name": case.name, **estimates(case.config)} for case in plan.cases],
        "hard_timeout_seconds": None,
        "effective_thread_count": None,
        "memory_limit_enforced": False,
    }
