"""Exact version-1 RF wire contracts; no optional backend imports or execution."""

import math
import re
from typing import cast

from ..benchmarks.ml_runtime import PARAMETERS
from ..datasets.random_forest import BUDGET, POLICY, RECIPE, SIZES, WORKLOAD, managed_bytes
from ..discovery.report import validate_report
from .validation import (
    ReportValidationError,
    enforce_value_limits,
    integer,
    number,
    record,
    text,
    timestamp,
    validate_timing,
)


def require(condition: bool, path: str, message: str) -> None:
    if not condition:
        raise ReportValidationError(path, message)


def obj(value: object, path: str = "$") -> dict[str, object]:
    require(isinstance(value, dict), path, "expected object")
    return cast(dict[str, object], value)


def items(value: object, path: str = "$") -> list[object]:
    require(isinstance(value, list), path, "expected array")
    return cast(list[object], value)


def digest(value: object, path: str) -> str:
    raw = text(value, path)
    require(re.fullmatch(r"[0-9a-f]{64}", raw) is not None, path, "expected SHA256")
    return raw


def fixed(value: object, expected: object, path: str) -> None:
    # bool and integer equality must not weaken the exact recipe contract.
    require(type(value) is type(expected), path, "wrong type")
    if isinstance(expected, dict):
        expected_map = cast(dict[str, object], expected)
        actual = record(value, path, set(expected_map))
        for key, item in expected_map.items():
            fixed(actual[key], item, f"{path}.{key}")
    elif isinstance(expected, list):
        expected_items = cast(list[object], expected)
        actual_items = items(value, path)
        require(len(actual_items) == len(expected_items), path, "wrong length")
        for index, (actual_item, expected_item) in enumerate(
            zip(actual_items, expected_items, strict=True)
        ):
            fixed(actual_item, expected_item, f"{path}[{index}]")
    else:
        require(value == expected, path, "unsupported value")


def recipe() -> dict[str, object]:
    return {
        "policy": POLICY,
        "workload": WORKLOAD,
        "dataset": RECIPE,
        "training_rows": list(SIZES),
        "features": 16,
        "evaluation_rows": 2048,
        "train_seed": 42,
        "evaluation_seed": 43,
        "parameters": dict(PARAMETERS),
        "prediction_warmups": 1,
        "prediction_samples": 5,
        "fits": 1,
        "managed_array_budget": BUDGET,
        "managed_array_estimate": managed_bytes(),
        "requested_device": "cpu",
        "hard_timeout_seconds": None,
    }


def validate_context(value: object) -> None:
    context = record(
        value,
        "context",
        {
            "host_label",
            "source_revision",
            "source_hashes",
            "provenance",
            "hardware",
            "runtime",
            "recipe",
        },
    )
    for name in ("host_label", "source_revision"):
        text(context[name], f"context.{name}", nonblank=True)
    require(context["provenance"] in ("native", "simulated"), "context.provenance", "invalid")
    hashes = obj(context["source_hashes"], "source_hashes")
    require(bool(hashes), "source_hashes", "must identify executed sources")
    for path, sha in hashes.items():
        require(
            not path.startswith(("/", "\\")) and ".." not in path.split("/"),
            "source_hashes",
            "unsafe source path",
        )
        digest(sha, f"source_hashes.{path}")
    validate_report(context["hardware"])
    runtime = record(
        context["runtime"], "runtime", {"versions", "thread_environment", "threadpools"}
    )
    versions = record(
        runtime["versions"],
        "versions",
        {
            "application",
            "python",
            "interpreter",
            "architecture",
            "numpy",
            "scikit-learn",
            "scipy",
            "joblib",
            "threadpoolctl",
            "narwhals",
            "cloudpickle",
        },
    )
    for key, version in versions.items():
        if version is not None:
            text(version, f"versions.{key}", nonblank=True)
    env = record(
        runtime["thread_environment"],
        "thread_environment",
        {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"},
    )
    for key, setting in env.items():
        if setting is not None:
            text(setting, f"thread_environment.{key}")
    if runtime["threadpools"] is not None:
        for pool in items(runtime["threadpools"], "threadpools"):
            obj(pool, "threadpool")
    fixed(context["recipe"], recipe(), "recipe")


def dataset(value: object, rows: int, seed: int) -> dict[str, object]:
    data = record(
        value,
        "dataset",
        {
            "recipe",
            "rng",
            "seed",
            "numpy",
            "rows",
            "features",
            "x_dtype",
            "y_dtype",
            "layout",
            "x_sha256",
            "y_sha256",
            "class_counts",
        },
    )
    for key, expected in {
        "recipe": RECIPE,
        "rng": "PCG64",
        "seed": seed,
        "rows": rows,
        "features": 16,
        "x_dtype": "<f4",
        "y_dtype": "|u1",
        "layout": "C",
    }.items():
        fixed(data[key], expected, f"dataset.{key}")
    text(data["numpy"], "dataset.numpy", nonblank=True)
    digest(data["x_sha256"], "dataset.x_sha256")
    digest(data["y_sha256"], "dataset.y_sha256")
    counts = items(data["class_counts"], "dataset.class_counts")
    require(len(counts) == 2, "dataset.class_counts", "expected two classes")
    require(
        sum(integer(n, "class_count", 1) for n in counts) == rows, "class_counts", "sum mismatch"
    )
    return data


def validate_quality(
    value: object, training: dict[str, object], evaluation: dict[str, object]
) -> None:
    quality = record(
        value,
        "quality",
        {
            "correct",
            "evaluated",
            "confusion",
            "accuracy",
            "baseline_class",
            "baseline_correct",
            "baseline_accuracy",
            "accuracy_delta",
        },
    )
    matrix = items(quality["confusion"], "confusion")
    require(len(matrix) == 2, "confusion", "expected 2x2")
    cells: list[list[int]] = []
    for row in matrix:
        values = items(row, "confusion.row")
        require(len(values) == 2, "confusion.row", "expected two columns")
        cells.append([integer(n, "confusion.cell") for n in values])
    eval_counts = items(evaluation["class_counts"])
    train_counts = items(training["class_counts"])
    require([sum(row) for row in cells] == eval_counts, "confusion", "class totals disagree")
    correct = cells[0][0] + cells[1][1]
    baseline = int(
        integer(train_counts[1], "train_count") > integer(train_counts[0], "train_count")
    )
    baseline_correct = integer(eval_counts[baseline], "eval_count")
    for key, expected in {
        "correct": correct,
        "evaluated": 2048,
        "baseline_class": baseline,
        "baseline_correct": baseline_correct,
    }.items():
        fixed(quality[key], expected, f"quality.{key}")
    for key, expected in {
        "accuracy": correct / 2048,
        "baseline_accuracy": baseline_correct / 2048,
        "accuracy_delta": (correct - baseline_correct) / 2048,
    }.items():
        require(
            math.isclose(number(quality[key], key), expected, rel_tol=0, abs_tol=1e-15),
            key,
            "arithmetic mismatch",
        )


TRIAL_FIELDS = {
    "format",
    "version",
    "comparison_id",
    "case_id",
    "trial_id",
    "rows",
    "started_at",
    "finished_at",
    "context",
    "status",
    "phase",
    "reason",
    "warnings",
    "training",
    "evaluation",
    "parameters",
    "structure",
    "stages",
    "quality",
    "output_sha256",
    "validated_outputs",
}
STAGES = ("preparation", "initialization", "training", "prediction", "evaluation")


def validate_trial(value: object) -> dict[str, object]:
    enforce_value_limits(value)
    trial = record(value, "trial", TRIAL_FIELDS)
    fixed(trial["format"], "rf_training_trial", "format")
    fixed(trial["version"], "1.0", "version")
    rows = integer(trial["rows"], "rows")
    require(rows in SIZES, "rows", "outside policy")
    fixed(trial["case_id"], f"train-{rows}", "case_id")
    for key in ("trial_id", "comparison_id"):
        text(trial[key], key, nonblank=True)
    require(
        timestamp(trial["finished_at"], "finished_at")
        >= timestamp(trial["started_at"], "started_at"),
        "finished_at",
        "precedes start",
    )
    validate_context(trial["context"])
    status = text(trial["status"], "status")
    require(status in ("ok", "error", "invalid_result", "interrupted"), "status", "unsupported")
    warnings = items(trial["warnings"], "warnings")
    for warning in warnings:
        text(warning, "warning", nonblank=True)
    stages = obj(trial["stages"], "stages")
    require(set(stages) <= set(STAGES), "stages", "unknown stage")
    present = [name for name in STAGES if name in stages]
    require(present == list(STAGES[: len(present)]), "stages", "missing preceding stage")
    count = integer(trial["validated_outputs"], "validated_outputs")
    require(count <= 6, "validated_outputs", "too many outputs")
    for name, timing in stages.items():
        validate_timing(timing, f"stages.{name}", max(count - 1, 1) if name == "prediction" else 1)
    require((count >= 2) == ("prediction" in stages), "prediction", "sample count mismatch")
    training = dataset(trial["training"], rows, 42) if trial["training"] is not None else None
    evaluation = dataset(trial["evaluation"], 2048, 43) if trial["evaluation"] is not None else None
    if trial["parameters"] is not None:
        record(trial["parameters"], "parameters", set(PARAMETERS))
        if status != "invalid_result" or trial["phase"] != "initialization":
            fixed(trial["parameters"], PARAMETERS, "parameters")
    if trial["structure"] is not None:
        structure = record(
            trial["structure"], "structure", {"classes", "trees", "nodes", "max_depth"}
        )
        fixed(structure["classes"], [0, 1], "classes")
        fixed(structure["trees"], 32, "trees")
        require(32 <= integer(structure["nodes"], "nodes") <= 16352, "nodes", "outside bound")
        require(integer(structure["max_depth"], "max_depth") <= 8, "max_depth", "outside bound")
        require("training" in stages, "structure", "without completed fit")
    if trial["quality"] is not None:
        require(
            training is not None and evaluation is not None and count == 6,
            "quality",
            "missing validated inputs/outputs",
        )
        assert training is not None and evaluation is not None
        validate_quality(trial["quality"], training, evaluation)
        digest(trial["output_sha256"], "output_sha256")
        require("evaluation" in stages, "quality", "missing evaluation timing")
    else:
        require(trial["output_sha256"] is None, "output_sha256", "without quality")
    if status == "ok":
        require(set(stages) == set(STAGES) and count == 6, "stages", "incomplete success")
        require(
            all(
                trial[key] is not None
                for key in (
                    "training",
                    "evaluation",
                    "parameters",
                    "structure",
                    "quality",
                    "output_sha256",
                )
            ),
            "trial",
            "incomplete successful evidence",
        )
        fixed(trial["phase"], "complete", "phase")
        require(trial["reason"] is None, "reason", "success has failure reason")
        low = number(obj(trial["quality"])["accuracy_delta"], "accuracy_delta") <= 0
        fixed(
            warnings,
            ["Accuracy did not exceed the training-majority baseline."] if low else [],
            "warnings",
        )
    else:
        text(trial["reason"], "reason", nonblank=True)
        require(trial["phase"] in (*STAGES, "warmup"), "phase", "invalid failure phase")
        ordered_phases = (
            "preparation",
            "initialization",
            "training",
            "warmup",
            "prediction",
            "evaluation",
        )
        phase_index = ordered_phases.index(str(trial["phase"]))
        require(
            all(ordered_phases.index(stage) <= phase_index for stage in stages),
            "stages",
            "completed stage follows the reported failure",
        )
    if "initialization" in stages:
        require(training is not None and evaluation is not None, "dataset", "missing prepared data")
    if "training" in stages:
        require(trial["parameters"] is not None, "parameters", "missing initialized parameters")
    if count:
        require(trial["structure"] is not None, "structure", "missing validated fitted structure")
    return trial


def validate_plan(value: object) -> dict[str, object]:
    enforce_value_limits(value)
    plan = record(
        value, "plan", {"format", "version", "comparison_id", "created_at", "context", "cases"}
    )
    fixed(plan["format"], "rf_training_plan", "format")
    fixed(plan["version"], "1.0", "version")
    text(plan["comparison_id"], "comparison_id", nonblank=True)
    timestamp(plan["created_at"], "created_at")
    validate_context(plan["context"])
    fixed(plan["cases"], [{"case_id": f"train-{n}", "rows": n} for n in SIZES], "cases")
    return plan


def validate_manifest(value: object, plan: dict[str, object]) -> dict[str, object]:
    enforce_value_limits(value)
    manifest = record(
        value,
        "manifest",
        {"format", "version", "comparison_id", "finished_at", "generation_seconds", "outcomes"},
    )
    fixed(manifest["format"], "rf_training_manifest", "format")
    fixed(manifest["version"], "1.0", "version")
    fixed(manifest["comparison_id"], plan["comparison_id"], "comparison_id")
    require(
        timestamp(manifest["finished_at"], "finished_at")
        >= timestamp(plan["created_at"], "created_at"),
        "finished_at",
        "precedes plan",
    )
    if manifest["generation_seconds"] is not None:
        number(manifest["generation_seconds"], "generation_seconds", nonnegative=True)
    outcomes = items(manifest["outcomes"], "outcomes")
    require(len(outcomes) == 3, "outcomes", "expected all three cases")
    references: set[str] = set()
    trial_ids: set[str] = set()
    stopped = False
    for rows, raw in zip(SIZES, outcomes, strict=True):
        outcome = record(
            raw, "outcome", {"case_id", "status", "reason", "report", "sha256", "trial_id"}
        )
        fixed(outcome["case_id"], f"train-{rows}", "case_id")
        status = text(outcome["status"], "status")
        require(
            status
            in (
                "ok",
                "error",
                "invalid_result",
                "interrupted",
                "unavailable",
                "rejected",
                "not_run",
                "write_failed",
            ),
            "status",
            "unsupported",
        )
        if stopped:
            fixed(status, "not_run", "status")
        if status in ("not_run", "write_failed", "interrupted"):
            stopped = True
        if status == "ok":
            require(outcome["reason"] is None, "reason", "success with reason")
        else:
            text(outcome["reason"], "reason", nonblank=True)
        if status in ("ok", "error", "invalid_result", "interrupted"):
            ref = text(outcome["report"], "report", nonblank=True)
            trial_id = text(outcome["trial_id"], "trial_id", nonblank=True)
            require(
                ref not in references and trial_id not in trial_ids, "report", "duplicate attempt"
            )
            references.add(ref)
            trial_ids.add(trial_id)
            digest(outcome["sha256"], "sha256")
            require(manifest["generation_seconds"] is not None, "generation_seconds", "missing")
        else:
            require(
                all(outcome[key] is None for key in ("report", "sha256", "trial_id")),
                "outcome",
                "manifest-only status has a report",
            )
    return manifest
