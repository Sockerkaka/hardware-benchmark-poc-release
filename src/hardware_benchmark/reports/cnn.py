"""Offline CNN evidence validation and deterministic, coverage-preserving Markdown."""

import html
import re
from pathlib import Path
from statistics import median
from typing import cast

from ..discovery.report import validate_report
from ..experiments.cnn_plan import Plan, estimates, identity, parse_plan, preview, read_json
from .validation import enforce_value_limits, integer, number, record, text, timestamp


def items(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError("Expected array")
    return cast(list[object], value)


def mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError("Expected object")
    return cast(dict[str, object], value)


def digest(value: object) -> None:
    if re.fullmatch(r"[0-9a-f]{64}", text(value, "digest")) is None:
        raise ValueError("Expected SHA256")


def equal(value: object, expected: object) -> None:
    # Canonical JSON also distinguishes booleans from integer counts.
    import json

    if json.dumps(value, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError("Evidence disagrees with its saved plan or format")


def read_session(directory: Path) -> tuple[Plan, dict[str, object]]:
    raw = record(
        read_json(directory / "plan.json"),
        "session",
        {"format", "session_id", "created_at", "preview", "context"},
    )
    equal(raw["format"], "cnn-session-1")
    text(raw["session_id"], "session_id", nonblank=True)
    timestamp(raw["created_at"], "created_at")
    resolution = mapping(raw["preview"])
    plan = parse_plan(resolution.get("plan"))
    equal(resolution, preview(plan))
    context = record(
        raw["context"],
        "context",
        {"host_label", "source_revision", "source_hashes", "provenance", "hardware", "runtime"},
    )
    for key in ("host_label", "source_revision"):
        text(context[key], key, nonblank=True)
    if context["provenance"] not in ("native", "simulated"):
        raise ValueError("Invalid provenance")
    hashes = mapping(context["source_hashes"])
    if not hashes:
        raise ValueError("Missing source identity")
    for value in hashes.values():
        digest(value)
    validate_report(context["hardware"])
    runtime = record(
        context["runtime"],
        "runtime",
        {
            "application",
            "python",
            "numpy",
            "psutil",
            "platform",
            "machine",
            "thread_environment",
            "effective_thread_count",
            "requested_device",
            "placement",
            "dtype",
        },
    )
    for key in ("application", "python", "numpy", "psutil", "platform", "machine"):
        text(runtime[key], key, nonblank=True)
    equal(runtime["effective_thread_count"], None)
    equal(runtime["requested_device"], "cpu")
    equal(runtime["placement"], "declared_cpu_numpy_backend")
    equal(runtime["dtype"], "float64")
    env = record(
        runtime["thread_environment"],
        "thread_environment",
        {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"},
    )
    for value in env.values():
        if value is not None:
            text(value, "thread setting")
    return plan, raw


def trial_identity(plan: Plan, case_index: int, trial: int) -> dict[str, object]:
    config = plan.cases[case_index].config.to_dict()
    return {
        "plan_sha256": identity(plan.to_dict()),
        "case_index": case_index,
        "case_sha256": identity({"workload": "numpy-cnn-sgd-1", "config": config}),
        "trial": trial,
        "model_seed": plan.cases[case_index].config.model_seed + trial,
    }


def validate_trial(value: object, plan: Plan, case_index: int, trial: int) -> dict[str, object]:
    enforce_value_limits(value)
    raw = record(value, "trial", {"format", "identity", "status", "error", "progress"})
    equal(raw["format"], "cnn-trial-1")
    equal(raw["identity"], trial_identity(plan, case_index, trial))
    if raw["status"] not in ("ok", "error", "cancelled"):
        raise ValueError("Invalid trial status")
    progress = mapping(raw["progress"])
    config = plan.cases[case_index].config
    required = {
        "phase",
        "datasets",
        "generation_seconds",
        "initialize_seconds",
        "initial_model_sha256",
        "initial_train_loss",
        "epoch_seconds",
        "completed_updates",
        "train_loss",
        "train_accuracy",
        "evaluation_loss",
        "accuracy",
        "majority_accuracy",
        "above_majority",
        "evaluate_seconds",
        "prediction_seconds",
        "prediction_sha256",
        "final_model_sha256",
    }
    if not set(progress) <= required:
        raise ValueError("Unknown progress fields")
    phase = progress.get("phase")
    if phase not in (
        "generate",
        "initialize",
        "initial_quality",
        "train",
        "evaluate",
        "predict",
        "complete",
    ):
        raise ValueError("Invalid phase")
    if raw["status"] == "ok":
        equal(raw["error"], None)
        if set(progress) != required:
            raise ValueError("Missing successful trial fields")
        equal(phase, "complete")
    else:
        text(raw["error"], "error", nonblank=True)
        if phase == "complete":
            raise ValueError("Failed trial cannot be complete")
    for key in (
        "generation_seconds",
        "initialize_seconds",
        "initial_train_loss",
        "train_loss",
        "evaluation_loss",
        "evaluate_seconds",
    ):
        if key in progress:
            number(progress[key], key, nonnegative=True)
    for key in ("train_accuracy", "accuracy", "majority_accuracy"):
        if key in progress and not 0 <= number(progress[key], key) <= 1:
            raise ValueError("Accuracy outside [0, 1]")
    if "majority_accuracy" in progress:
        equal(progress["majority_accuracy"], 0.5)
        equal(progress.get("above_majority"), number(progress.get("accuracy"), "accuracy") > 0.5)
    for key, maximum in (("epoch_seconds", config.epochs), ("prediction_seconds", 3)):
        if key in progress:
            values = items(progress[key])
            if len(values) > maximum or (raw["status"] == "ok" and len(values) != maximum):
                raise ValueError("Incomplete/excess timing samples")
            for sample in values:
                number(sample, key, nonnegative=True)
    if "completed_updates" in progress:
        updates = integer(progress["completed_updates"], "completed_updates")
        maximum = estimates(config)["updates_per_trial"]
        completed_epochs = len(items(progress.get("epoch_seconds", [])))
        per_epoch = (config.examples + config.batch_size - 1) // config.batch_size
        if not completed_epochs * per_epoch <= updates <= maximum:
            raise ValueError("Invalid completed work count")
        if raw["status"] == "ok" and updates != maximum:
            raise ValueError("Incomplete training work")
    for key in ("initial_model_sha256", "final_model_sha256"):
        if key in progress:
            hashes = items(progress[key])
            if len(hashes) != 4:
                raise ValueError("Expected four parameter hashes")
            for value in hashes:
                digest(value)
    if "prediction_sha256" in progress:
        digest(progress["prediction_sha256"])
    if "datasets" in progress:
        datasets = record(progress["datasets"], "datasets", {"train", "evaluation"})
        for split, count in (
            ("train", config.examples),
            ("evaluation", config.evaluation_examples),
        ):
            dataset = record(
                datasets[split], split, {"x_sha256", "y_sha256", "shape", "bytes", "class_counts"}
            )
            for key in ("x_sha256", "y_sha256"):
                digest(dataset[key])
            equal(dataset["shape"], [count, config.rows, config.columns])
            equal(dataset["class_counts"], [count // 2, count // 2])
            equal(dataset["bytes"], count * (config.rows * config.columns + 1) * 8)
        if mapping(datasets["train"])["x_sha256"] == mapping(datasets["evaluation"])["x_sha256"]:
            raise ValueError("Training and evaluation have identical content")
    return raw


def summarize(directory: Path) -> dict[str, object]:
    """Read fixed local names only; interrupted/missing/invalid trials remain visible."""
    plan, session = read_session(directory)
    rows: list[dict[str, object]] = []
    dataset_identities: dict[str, object] = {}
    for index, case in enumerate(plan.cases):
        for trial in range(plan.trials):
            stem = f"case-{index}-trial-{trial}"
            path = directory / f"{stem}.json"
            row: dict[str, object] = {
                "case": case.name,
                "trial": trial,
                "status": "not_run",
                "reason": "No started trial record",
                "result": None,
            }
            try:
                started_path = directory / f"{stem}.started.json"
                # Links are not part of this flat immutable evidence format.
                if path.is_symlink() or started_path.is_symlink():
                    raise ValueError("Linked trial artifacts are not supported")
                if started_path.exists():
                    equal(read_json(started_path), trial_identity(plan, index, trial))
                    row.update(status="interrupted", reason="Started; no completed result")
                if path.exists():
                    if not started_path.exists():
                        raise ValueError("Result has no started record")
                    result = validate_trial(read_json(path), plan, index, trial)
                    progress = mapping(result["progress"])
                    if "datasets" in progress:
                        # Same recipe/shape/seed/count must identify the same bytes across trials/cases.
                        key = identity(
                            {
                                name: value
                                for name, value in case.config.to_dict().items()
                                if name
                                in ("rows", "columns", "examples", "evaluation_examples", "seed")
                            }
                        )
                        if key in dataset_identities:
                            equal(progress["datasets"], dataset_identities[key])
                        dataset_identities[key] = progress["datasets"]
                    row.update(status=result["status"], reason=result["error"], result=result)
            except (OSError, ValueError, TypeError, UnicodeError) as error:
                row.update(status="invalid_report", reason=str(error), result=None)
            rows.append(row)
    return {
        "format": "cnn-summary-1",
        "session": session,
        "rows": rows,
        "all_ok": all(row["status"] == "ok" for row in rows),
    }


def render(summary: dict[str, object]) -> str:
    session = mapping(summary["session"])
    plan = parse_plan(mapping(session["preview"])["plan"])

    def escape(value: object) -> str:
        return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ")

    lines = [
        "# CPU CNN experiment",
        "",
        escape(plan.question),
        "",
        f"Varied settings: {', '.join(plan.varied_axes) or 'none (repeatability)'}. All other plan settings are fixed.",
        "",
        "Each trial starts fresh. Epoch timings are successive training work, not independent trials.",
        "Training includes shuffle, batches, forward/backpropagation, SGD updates and finite checks;",
        "generation, initialization, quality evaluation, prediction and persistence are outside training timing.",
        "Prediction samples include batches, output allocation and finite checks; one warmup is excluded.",
        "",
        "| Case | Trial | Outcome | Train seconds (sum of epochs) | Prediction median seconds | Held-out accuracy |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for raw in items(summary["rows"]):
        row = mapping(raw)
        train_seconds = prediction_seconds = accuracy = "unavailable"
        if row["status"] == "ok":
            progress = mapping(mapping(row["result"])["progress"])
            train_seconds = (
                f"{sum(number(v, 'epoch') for v in items(progress['epoch_seconds'])):.9f}"
            )
            prediction_seconds = f"{median(number(v, 'prediction') for v in items(progress['prediction_seconds'])):.9f}"
            accuracy = f"{number(progress['accuracy'], 'accuracy'):.3f}"
        lines.append(
            f"| {row['case']} | {row['trial']} | {row['status']} | {train_seconds} | {prediction_seconds} | {accuracy} |"
        )
        if row["reason"]:
            lines.append(
                f"\n{escape(row['case'])}, trial {row['trial']}: {escape(row['reason'])}\n"
            )
    lines.extend(
        [
            "",
            "Balanced synthetic line classification; majority accuracy is 0.5. Completion does not require beating it.",
            "Speed and quality are separate observations. Shape changes also change task geometry and work.",
            "Float64 NumPy CPU reference, not GPU performance or a general ML score. Fixed serial case order may bias timings.",
            "Memory/work estimates are preflight estimates, not measured peaks or enforced limits. No hard timeout.",
            "Effective thread count, thermal/power state and competing load are unknown. No cross-session ranking is supported.",
            "Raw per-epoch/prediction timings, hashes, configurations and partial work are retained in JSON.",
            "",
        ]
    )
    return "\n".join(lines)
