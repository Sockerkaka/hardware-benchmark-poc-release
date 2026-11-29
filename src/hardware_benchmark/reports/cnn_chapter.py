"""Read-only internal CNN chapter view of closed, trusted saved evidence.

The caller must ensure the producing worker has exited and no one is modifying the
folder. This reader does not determine liveness, launch work, or render reports. The
declared family session ID is an identifier, not proof of a combined session or origin.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from ..experiments.rf_profiles import read_json
from .chapter_models import Metric, Statistics
from .rf_validation import items, obj, require
from .torch_report import summarize
from .validation import integer, number, text

TRAINING_BOUNDARY = "Sum of completed epoch-loop durations; excludes other trial stages."
PREDICTION_BOUNDARY = "Median of five timed predictions of the 128-image held-out batch."
ACCURACY_BOUNDARY = "Final accuracy on the synthetic 128-image held-out set."
LOSS_BOUNDARY = "Final loss on the synthetic 128-image held-out set."


@dataclass(frozen=True, slots=True)
class Trial:
    trial_id: str
    training_images: int
    expected_steps: int
    completed_steps: int | None
    status: str
    reason: str | None
    training: Metric | None
    prediction: Metric | None
    held_out_accuracy: Metric | None
    held_out_loss: Metric | None
    quality_pass: bool | None


@dataclass(frozen=True, slots=True)
class Case:
    training_images: int
    planned: int
    completed: int
    training: Statistics
    prediction: Statistics
    held_out_accuracy: Statistics
    held_out_loss: Statistics


@dataclass(frozen=True, slots=True)
class Settings:
    workload: str
    dataset: str
    requested_device: str
    dtype: str
    image_shape: tuple[int, ...]
    parameters: int
    optimizer: str
    epochs: int
    batch_size: int
    held_out_size: int
    prediction_warmups: int
    prediction_samples: int
    dataset_seed: int
    model_seed: int
    requested_intraop_threads: int
    requested_interop_threads: int


@dataclass(frozen=True, slots=True)
class CnnChapter:
    suite: str
    question: str
    settings: Settings
    declared_session_id: str | None
    plan_identity: str
    context_available: bool
    dataset_metadata_available: bool
    trials: tuple[Trial, ...]
    cases: tuple[Case, ...]
    limitations: tuple[str, ...]
    sources: tuple[str, ...]


def _optional_number(value: object, name: str) -> float | None:
    return None if value is None else number(value, name)


def _statistics(raw: object, unit: str, boundary: str) -> Statistics:
    data = obj(raw)
    return Statistics(
        trial_ids=tuple(text(value, "trial_id") for value in items(data["trial_ids"])),
        n=integer(data["n"], "n"),
        mean=_optional_number(data["mean"], "mean"),
        median=_optional_number(data["median"], "median"),
        minimum=_optional_number(data["min"], "min"),
        maximum=_optional_number(data["max"], "max"),
        sample_sd=_optional_number(data["sample_sd"], "sample_sd"),
        unit=unit,
        boundary=boundary,
    )


def _trial(raw: object) -> Trial:
    trial = obj(raw)
    slot = obj(trial["slot"])
    observations = obj(trial["observations"])
    status = text(trial["status"], "status")
    reason = trial.get("reason")
    training = prediction = accuracy = loss = None
    quality_pass = None
    if status == "ok":
        training = Metric(
            sum(
                number(obj(epoch)["seconds"], "epoch.seconds")
                for epoch in items(observations["epochs"])
            ),
            "s",
            TRAINING_BOUNDARY,
        )
        prediction = Metric(
            median(
                number(value, "prediction_seconds")
                for value in items(observations["prediction_seconds"])
            ),
            "s",
            PREDICTION_BOUNDARY,
        )
        quality = obj(observations["final_held_out_quality"])
        accuracy = Metric(number(quality["accuracy"], "accuracy"), "fraction", ACCURACY_BOUNDARY)
        loss = Metric(number(quality["loss"], "loss"), "loss", LOSS_BOUNDARY)
        gate = observations["quality_pass"]
        require(type(gate) is bool, "quality_pass", "expected boolean")
        quality_pass = gate if isinstance(gate, bool) else None
    steps = observations.get("completed_steps")
    return Trial(
        trial_id=text(slot["trial_id"], "trial_id"),
        training_images=integer(slot["size"], "size"),
        expected_steps=integer(slot["expected_steps"], "expected_steps"),
        completed_steps=None if steps is None else integer(steps, "completed_steps"),
        status=status,
        reason=None if reason is None else text(reason, "reason"),
        training=training,
        prediction=prediction,
        held_out_accuracy=accuracy,
        held_out_loss=loss,
        quality_pass=quality_pass,
    )


def read_cnn_chapter(folder: Path) -> CnnChapter:
    """Map an already-closed CNN evidence folder, raising on invalid evidence.

    No status is a liveness guarantee; missing optional metadata is represented as
    unavailable. A corrupt required record rejects this family rather than fabricating
    individual results. Existing reader exceptions identify the offending field.
    """
    summary = summarize(folder)
    plan = obj(summary["plan"])
    profile = obj(plan["profile"])
    recipe = obj(plan["recipe"])
    session = obj(read_json(folder / "session.json"))
    session_id = None
    if "session_id" in session:
        session_id = text(session["session_id"], "session_id")
        require(
            re.fullmatch(r"[0-9a-f]{32}", session_id) is not None,
            "session_id",
            "invalid declared session ID",
        )
    # Presence does not establish execution placement or dataset compatibility.
    context = summary["context"]
    datasets = summary["datasets"]
    if (folder / "context.json").exists():
        obj(context, "context")
    if (folder / "datasets.json").exists():
        obj(datasets, "datasets")
    settings = Settings(
        workload=text(recipe["workload"], "workload"),
        dataset=text(recipe["dataset"], "dataset"),
        requested_device=text(recipe["device"], "device"),
        dtype=text(recipe["dtype"], "dtype"),
        image_shape=tuple(integer(value, "shape") for value in items(recipe["shape"])),
        parameters=integer(recipe["parameters"], "parameters"),
        optimizer=text(recipe["optimizer"], "optimizer"),
        epochs=integer(recipe["epochs"], "epochs"),
        batch_size=integer(recipe["batch_size"], "batch_size"),
        held_out_size=integer(recipe["held_out_size"], "held_out_size"),
        prediction_warmups=integer(recipe["prediction_warmups"], "prediction_warmups"),
        prediction_samples=integer(recipe["prediction_samples"], "prediction_samples"),
        dataset_seed=integer(profile["dataset_seed"], "dataset_seed"),
        model_seed=integer(profile["model_seed"], "model_seed"),
        requested_intraop_threads=integer(recipe["intraop_threads"], "intraop_threads"),
        requested_interop_threads=integer(recipe["interop_threads"], "interop_threads"),
    )
    trials = tuple(_trial(raw) for raw in items(summary["trials"]))
    cases: list[Case] = []
    for raw in items(summary["groups"]):
        group = obj(raw)
        size = integer(group["training_size"], "training_size")
        training = _statistics(group["training_seconds"], "s", TRAINING_BOUNDARY)
        cases.append(
            Case(
                training_images=size,
                planned=sum(trial.training_images == size for trial in trials),
                completed=training.n,
                training=training,
                prediction=_statistics(
                    group["prediction_trial_median_seconds"], "s", PREDICTION_BOUNDARY
                ),
                held_out_accuracy=_statistics(
                    group["held_out_accuracy"], "fraction", ACCURACY_BOUNDARY
                ),
                held_out_loss=_statistics(group["held_out_loss"], "loss", LOSS_BOUNDARY),
            )
        )
    return CnnChapter(
        suite="Synthetic CPU CNN",
        question=text(profile["question"], "question"),
        settings=settings,
        declared_session_id=session_id,
        plan_identity=text(plan["identity"], "plan.identity"),
        context_available=context is not None,
        dataset_metadata_available=datasets is not None,
        trials=trials,
        cases=tuple(cases),
        limitations=(
            "Synthetic task; not evidence of natural-image performance.",
            "Prediction samples and epochs are not independent trials.",
            "Completed low-quality trials remain included; inspect each quality gate.",
            "No per-trial telemetry, phase timeline or cross-family score is inferred.",
            "A declared session ID or metadata presence does not prove execution placement or origin.",
        ),
        sources=(
            "session.json",
            "plan.json",
            "trial records and commits",
            "optional context.json and datasets.json",
        ),
    )
