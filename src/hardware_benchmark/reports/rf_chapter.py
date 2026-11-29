"""Read-only RF chapter view of finished, quiescent family evidence.

The caller must ensure the producing worker has exited and nobody is modifying the
folder. This adapter does not check liveness, run workers, recover files, or render.
"""

from dataclasses import dataclass
from pathlib import Path

from .chapter_models import Metric, Statistics
from .rf_experiment_summary import statistics, summarize
from .rf_validation import items, obj
from .validation import integer, number, text

TRAINING_BOUNDARY = "One timed RandomForestClassifier fit; excludes other trial stages."
PREDICTION_BOUNDARY = "Median of five timed predictions on 2,048 held-out rows."
ACCURACY_BOUNDARY = "Accuracy on the synthetic 2,048-row held-out set."
BASELINE_BOUNDARY = "Accuracy of the training-majority baseline on the held-out set."
DELTA_BOUNDARY = "Held-out accuracy minus training-majority baseline accuracy."


@dataclass(frozen=True, slots=True)
class Trial:
    trial_id: str
    index: int
    training_rows: int
    repetition: int
    status: str
    phase: str
    reason: str | None
    group_id: str | None
    included: bool
    warnings: tuple[str, ...]
    training: Metric | None
    prediction: Metric | None
    held_out_accuracy: Metric | None
    baseline_accuracy: Metric | None
    accuracy_delta: Metric | None


@dataclass(frozen=True, slots=True)
class Case:
    training_rows: int
    group_id: str | None
    # Same size-wide session total in every condition group; never add across groups.
    planned_for_size: int
    included_trials: int
    training: Statistics
    prediction: Statistics
    held_out_accuracy: Statistics
    baseline_accuracy: Statistics
    accuracy_delta: Statistics


@dataclass(frozen=True, slots=True)
class Settings:
    workload: str
    dataset: str
    requested_device: str
    dtype: str
    model: str
    features: int
    trees: int
    max_depth: int
    requested_jobs: int
    held_out_size: int
    prediction_warmups: int
    prediction_samples: int
    dataset_seed: int
    evaluation_seed: int
    model_seed: int
    trials_per_size: int


@dataclass(frozen=True, slots=True)
class ConditionGroup:
    group_id: str
    reason: str
    source_revision: str
    provenance: str
    runtime_versions: tuple[tuple[str, str | None], ...]


@dataclass(frozen=True, slots=True)
class RfChapter:
    suite: str
    question: str
    settings: Settings
    declared_session_id: str
    plan_identity: str
    context_available: bool
    dataset_metadata_available: bool
    trials: tuple[Trial, ...]
    cases: tuple[Case, ...]
    groups: tuple[ConditionGroup, ...]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    sources: tuple[str, ...]


def _optional_number(value: object, name: str) -> float | None:
    return None if value is None else number(value, name)


def _statistics(raw: object, trial_ids: tuple[str, ...], unit: str, boundary: str) -> Statistics:
    data = obj(raw)
    return Statistics(
        trial_ids=trial_ids,
        n=integer(data["n"], "n"),
        mean=_optional_number(data["mean"], "mean"),
        median=_optional_number(data["median"], "median"),
        minimum=_optional_number(data["minimum"], "minimum"),
        maximum=_optional_number(data["maximum"], "maximum"),
        sample_sd=_optional_number(data["sample_sd"], "sample_sd"),
        unit=unit,
        boundary=boundary,
    )


def _trial(raw: object) -> Trial:
    row = obj(raw)
    measurement = row["measurement"]
    training = prediction = accuracy = baseline = delta = None
    if row["included"] and measurement is not None:
        data = obj(measurement)
        stages = obj(data["stages"])
        quality = obj(data["quality"])
        training = Metric(
            number(obj(stages["training"])["median_seconds"], "training"), "s", TRAINING_BOUNDARY
        )
        prediction = Metric(
            number(obj(stages["prediction"])["median_seconds"], "prediction"),
            "s",
            PREDICTION_BOUNDARY,
        )
        accuracy = Metric(number(quality["accuracy"], "accuracy"), "fraction", ACCURACY_BOUNDARY)
        baseline = Metric(
            number(quality["baseline_accuracy"], "baseline_accuracy"), "fraction", BASELINE_BOUNDARY
        )
        delta = Metric(
            number(quality["accuracy_delta"], "accuracy_delta"), "fraction", DELTA_BOUNDARY
        )
    reason = row["reason"]
    group = row["group"]
    return Trial(
        trial_id=text(row["attempt_id"], "attempt_id"),
        index=integer(row["index"], "index"),
        training_rows=integer(row["rows"], "rows"),
        repetition=integer(row["repetition"], "repetition"),
        status=text(row["status"], "status"),
        phase=text(row["phase"], "phase"),
        reason=None if reason is None else text(reason, "reason"),
        group_id=None if group is None else text(group, "group"),
        included=row["included"] is True,
        warnings=tuple(text(value, "warning") for value in items(row["warnings"])),
        training=training,
        prediction=prediction,
        held_out_accuracy=accuracy,
        baseline_accuracy=baseline,
        accuracy_delta=delta,
    )


def read_rf_chapter(folder: Path) -> RfChapter:
    """Map a closed RF evidence folder without writing to it.

    Per-trial malformed evidence is exposed as invalid_report by the existing RF
    reader. Invalid required session/plan evidence raises; optional evidence warnings
    and grouping exclusions remain visible. Liveness is the caller's responsibility.
    """
    summary = summarize(folder)
    plan = obj(summary["plan"])
    profile = obj(plan["profile"])
    recipe = obj(profile["fixed_recipe"])
    measurement = obj(recipe["measurement"])
    parameters = obj(measurement["parameters"])
    settings = Settings(
        workload=text(measurement["workload"], "workload"),
        dataset=text(measurement["dataset"], "dataset"),
        requested_device=text(measurement["requested_device"], "requested_device"),
        dtype=text(recipe["dtype"], "dtype"),
        model=text(recipe["model"], "model"),
        features=integer(measurement["features"], "features"),
        trees=integer(parameters["n_estimators"], "n_estimators"),
        max_depth=integer(parameters["max_depth"], "max_depth"),
        requested_jobs=integer(parameters["n_jobs"], "n_jobs"),
        held_out_size=integer(measurement["evaluation_rows"], "evaluation_rows"),
        prediction_warmups=integer(measurement["prediction_warmups"], "prediction_warmups"),
        prediction_samples=integer(measurement["prediction_samples"], "prediction_samples"),
        dataset_seed=integer(measurement["train_seed"], "train_seed"),
        evaluation_seed=integer(measurement["evaluation_seed"], "evaluation_seed"),
        model_seed=integer(parameters["random_state"], "random_state"),
        trials_per_size=integer(profile["trials_per_size"], "trials_per_size"),
    )
    trials = tuple(_trial(raw) for raw in summary["trials"])
    cases: list[Case] = []
    for raw in summary["cases"]:
        data = obj(raw)
        size = integer(data["rows"], "rows")
        ids = tuple(
            next(t.trial_id for t in trials if t.index == integer(i, "index"))
            for i in items(data["observation_indices"])
        )
        cases.append(_case(data, size, text(data["group"], "group"), trials, ids))
    for size in sorted({trial.training_rows for trial in trials}):
        if not any(case.training_rows == size for case in cases):
            empty = statistics([])
            data: dict[str, object] = {
                key: empty
                for key in (
                    "training_seconds",
                    "prediction_trial_medians_seconds",
                    "accuracy",
                    "baseline_accuracy",
                    "accuracy_delta",
                )
            }
            cases.append(_case(data, size, None, trials, ()))
    groups = tuple(_group(group) for group in summary["groups"])
    return RfChapter(
        suite="Synthetic CPU random forest",
        question=summary["question"],
        settings=settings,
        declared_session_id=summary["session_id"],
        plan_identity=text(plan["semantic_sha256"], "semantic_sha256"),
        context_available=summary["context"] is not None,
        dataset_metadata_available=summary["datasets"] is not None,
        trials=trials,
        cases=tuple(cases),
        groups=groups,
        warnings=tuple(summary["warnings"]),
        limitations=tuple(summary["limitations"])
        + (
            "Condition groups are separate; planned_for_size is shared across them, not a per-group quota.",
            "Group runtime versions and source revision are a subset; consult family evidence for complete conditions, including hardware.",
            "Incomplete checkpoint measurements remain in source evidence and are not promoted to complete trial metrics.",
            "A session ID or requested device does not prove execution placement or origin.",
        ),
        sources=(
            "session.json",
            "plan.json",
            "trial records and commits",
            "manifest.json or recovery-manifest.json",
            "context.json and datasets.json",
        ),
    )


def _group(group: dict[str, object]) -> ConditionGroup:
    conditions = obj(group["conditions"])
    context = obj(conditions["context"])
    versions = obj(obj(context["runtime"])["versions"])
    return ConditionGroup(
        group_id=text(group["id"], "id"),
        reason=text(group["reason"], "reason"),
        source_revision=text(context["source_revision"], "source_revision"),
        provenance=text(context["provenance"], "provenance"),
        runtime_versions=tuple(
            (key, None if value is None else text(value, key))
            for key, value in sorted(versions.items())
        ),
    )


def _case(
    data: dict[str, object],
    size: int,
    group: str | None,
    trials: tuple[Trial, ...],
    ids: tuple[str, ...],
) -> Case:
    training = _statistics(data["training_seconds"], ids, "s", TRAINING_BOUNDARY)
    return Case(
        training_rows=size,
        group_id=group,
        planned_for_size=sum(t.training_rows == size for t in trials),
        included_trials=training.n,
        training=training,
        prediction=_statistics(
            data["prediction_trial_medians_seconds"], ids, "s", PREDICTION_BOUNDARY
        ),
        held_out_accuracy=_statistics(data["accuracy"], ids, "fraction", ACCURACY_BOUNDARY),
        baseline_accuracy=_statistics(
            data["baseline_accuracy"], ids, "fraction", BASELINE_BOUNDARY
        ),
        accuracy_delta=_statistics(data["accuracy_delta"], ids, "fraction", DELTA_BOUNDARY),
    )
