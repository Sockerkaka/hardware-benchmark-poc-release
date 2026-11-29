"""One fresh fit, warmup, five predictions and held-out evaluation."""

from collections.abc import Callable
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from ..datasets.random_forest import (
    SIZES,
    InvalidData,
    Labels,
    Pools,
    describe,
    fingerprint,
)
from .cpu_baseline import summarize_timings, timing_to_dict
from .ml_runtime import PARAMETERS, Factory, Forest


class InvalidResult(ValueError):
    """A completed computation failed the numerical/structure contract."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def structure(model: Forest) -> dict[str, object]:
    trees = model.estimators_
    if not np.array_equal(model.classes_, [0, 1]) or len(trees) != 32:
        raise InvalidResult("Expected classes [0, 1] and 32 trees")
    nodes = sum(int(tree.tree_.node_count) for tree in trees)
    depth = max(int(tree.tree_.max_depth) for tree in trees)
    if not 32 <= nodes <= 16352 or not 0 <= depth <= 8:
        raise InvalidResult("Forest structure exceeds the recipe")
    return {"classes": [0, 1], "trees": 32, "nodes": nodes, "max_depth": depth}


def check_probabilities(
    output: NDArray[np.float64], rows: int, reference: NDArray[np.float64] | None = None
) -> None:
    if output.shape != (rows, 2) or not np.isfinite(output).all():
        raise InvalidResult("Probability shape or finite-value check failed")
    if np.any(output < 0) or np.any(output > 1):
        raise InvalidResult("Probabilities outside [0, 1]")
    if not np.allclose(output.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise InvalidResult("Probability rows do not sum to one")
    if reference is not None and not np.allclose(output, reference, atol=1e-12, rtol=0):
        raise InvalidResult("Repeated same-model predictions disagree")


def metrics(output: NDArray[np.float64], truth: Labels, training: Labels) -> dict[str, object]:
    predicted = np.argmax(output, axis=1)
    confusion = [
        [int(np.count_nonzero((truth == row) & (predicted == column))) for column in (0, 1)]
        for row in (0, 1)
    ]
    baseline_class = int(np.count_nonzero(training == 1) > np.count_nonzero(training == 0))
    correct = confusion[0][0] + confusion[1][1]
    baseline_correct = int(np.count_nonzero(truth == baseline_class))
    accuracy = correct / len(truth)
    baseline_accuracy = baseline_correct / len(truth)
    return {
        "correct": correct,
        "evaluated": len(truth),
        "confusion": confusion,
        "accuracy": accuracy,
        "baseline_class": baseline_class,
        "baseline_correct": baseline_correct,
        "baseline_accuracy": baseline_accuracy,
        "accuracy_delta": accuracy - baseline_accuracy,
    }


def run_trial(
    pools: Pools,
    rows: int,
    factory: Factory,
    comparison_id: str,
    context: dict[str, object],
    *,
    progress_callback: Callable[[str], None] | None = None,
    evidence_callback: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    if type(rows) is not int or rows not in SIZES:
        raise InvalidData("Training rows outside the fixed policy")
    stages: dict[str, object] = {}
    warnings: list[str] = []
    trial: dict[str, object] = {
        "format": "rf_training_trial",
        "version": "1.0",
        "comparison_id": comparison_id,
        "case_id": f"train-{rows}",
        "trial_id": str(uuid4()),
        "rows": rows,
        "started_at": utc_now(),
        "finished_at": None,
        "context": context,
        "status": "error",
        "phase": "preparation",
        "reason": None,
        "warnings": warnings,
        "training": None,
        "evaluation": None,
        "parameters": None,
        "structure": None,
        "stages": stages,
        "quality": None,
        "output_sha256": None,
        "validated_outputs": 0,
    }
    phase = "preparation"
    model: Forest | None = None

    def notify() -> None:
        trial["phase"] = phase
        if evidence_callback is not None:
            evidence_callback(trial)
        if progress_callback is not None:
            progress_callback(phase)

    try:
        notify()
        start = perf_counter()
        x = pools.train_x[:rows].copy(order="C")
        y = pools.train_y[:rows].copy(order="C")
        stages[phase] = timing_to_dict(summarize_timings([perf_counter() - start]))
        trial["training"] = describe(x, y, 42)
        trial["evaluation"] = describe(pools.evaluation_x, pools.evaluation_y, 43)
        phase = "initialization"
        notify()
        start = perf_counter()
        model = factory(**PARAMETERS)
        stages[phase] = timing_to_dict(summarize_timings([perf_counter() - start]))
        trial["parameters"] = model.get_params(deep=False)
        if trial["parameters"] != PARAMETERS:
            raise InvalidResult("Resolved estimator parameters differ from the frozen recipe")
        phase = "training"
        notify()
        start = perf_counter()
        model.fit(x, y)
        stages[phase] = timing_to_dict(summarize_timings([perf_counter() - start]))
        trial["structure"] = structure(model)
        if describe(x, y, 42) != trial["training"]:
            raise InvalidResult("Fit mutated training data")
        phase = "warmup"
        notify()
        reference = model.predict_proba(pools.evaluation_x)
        check_probabilities(reference, len(pools.evaluation_y))
        trial["validated_outputs"] = 1
        phase = "prediction"
        notify()
        samples: list[float] = []
        output = reference
        for index in range(5):
            start = perf_counter()
            output = model.predict_proba(pools.evaluation_x)
            elapsed = perf_counter() - start
            check_probabilities(output, len(pools.evaluation_y), reference)
            samples.append(elapsed)
            stages[phase] = timing_to_dict(summarize_timings(samples))
            trial["validated_outputs"] = index + 2
            if evidence_callback is not None:
                evidence_callback(trial)
        phase = "evaluation"
        notify()
        start = perf_counter()
        quality = metrics(output, pools.evaluation_y, y)
        stages[phase] = timing_to_dict(summarize_timings([perf_counter() - start]))
        trial["quality"] = quality
        trial["output_sha256"] = fingerprint(output)
        if describe(pools.evaluation_x, pools.evaluation_y, 43) != trial["evaluation"]:
            raise InvalidResult("Prediction mutated evaluation data")
        if float(str(quality["accuracy_delta"])) <= 0:
            warnings.append("Accuracy did not exceed the training-majority baseline.")
        trial["status"] = "ok"
        trial["phase"] = "complete"
    except (InvalidResult, InvalidData) as error:
        trial.update(status="invalid_result", phase=phase, reason=str(error))
    except (MemoryError, OSError) as error:
        trial.update(status="error", phase=phase, reason=str(error) or type(error).__name__)
    except KeyboardInterrupt:
        trial.update(status="interrupted", phase=phase, reason="Interrupted by user")
    finally:
        del model
        trial["finished_at"] = utc_now()
        if evidence_callback is not None:
            evidence_callback(trial)
    return trial
