"""Offline CNN summaries; each statistic identifies its independent trial population."""

import html
import json
import math
from pathlib import Path
from statistics import fmean, median, stdev

from ..experiments.rf_profiles import read_json
from ..experiments.torch_execution import outcomes, read_plan
from ..reports.rf_validation import items, obj, require
from ..reports.validation import integer, number, text
from ..storage import save_result_json

STATUSES = {
    "ok",
    "invalid_result",
    "error",
    "unavailable",
    "unsupported",
    "cancelled",
    "interrupted",
    "not_run",
}


def statistic(values: list[float], identifiers: list[str]) -> dict[str, object]:
    return {
        "trial_ids": identifiers,
        "n": len(values),
        "mean": fmean(values) if values else None,
        "median": median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "sample_sd": stdev(values) if len(values) > 1 else None,
    }


def validate_observations(observations: dict[str, object], size: int, complete: bool) -> None:
    if not observations:
        require(not complete, "observations", "successful trial has no observations")
        return
    epochs = items(observations.get("epochs"))
    require(len(epochs) <= 100, "epochs", "exceeds fixed work")
    steps = 0
    for index, raw in enumerate(epochs):
        epoch = obj(raw)
        require(epoch.get("epoch") == index, "epoch", "order mismatch")
        seconds = number(epoch.get("seconds"), "epoch.seconds")
        require(
            math.isfinite(seconds) and seconds >= 0,
            "epoch.seconds",
            "requires finite nonnegative seconds",
        )
        count = integer(epoch.get("steps"), "epoch.steps")
        require(0 <= count <= size // 32, "epoch.steps", "invalid step count")
        require(epoch.get("status") in ("ok", "cancelled"), "epoch.status", "invalid status")
        if epoch["status"] == "ok":
            require(count == size // 32, "epoch.steps", "completed epoch has incomplete work")
        steps += count
    require(
        observations.get("completed_steps") == steps,
        "completed_steps",
        "does not match epoch evidence",
    )
    for name in (
        "initial_training_quality",
        "initial_held_out_quality",
        "final_training_quality",
        "final_held_out_quality",
    ):
        if name not in observations:
            require(not complete, name, "missing completed measurement")
            continue
        quality = obj(observations[name])
        loss = number(quality.get("loss"), name + ".loss")
        accuracy = number(quality.get("accuracy"), name + ".accuracy")
        require(
            math.isfinite(loss) and loss >= 0 and 0 <= accuracy <= 1,
            name,
            "invalid quality measurement",
        )
    if complete:
        require(len(epochs) == 100 and steps == 100 * size // 32, "epochs", "fixed work incomplete")
        require(all(obj(e)["status"] == "ok" for e in epochs), "epochs", "incomplete epoch")
        samples = items(observations.get("prediction_seconds"))
        require(len(samples) == 5, "prediction_seconds", "requires five samples")
        for sample in samples:
            require(
                number(sample, "prediction_seconds") >= 0, "prediction_seconds", "negative time"
            )
        initial = obj(observations["initial_training_quality"])
        final = obj(observations["final_training_quality"])
        held = obj(observations["final_held_out_quality"])
        passed = (
            number(final["loss"], "loss") < number(initial["loss"], "loss")
            and number(held["accuracy"], "accuracy") >= 0.75
        )
        require(
            type(observations.get("quality_pass")) is bool
            and observations["quality_pass"] == passed,
            "quality_pass",
            "does not match raw quality",
        )


def summarize(folder: Path) -> dict[str, object]:
    plan = read_plan(folder)
    trials = outcomes(folder)
    coverage = dict.fromkeys(sorted(STATUSES), 0)
    groups: list[dict[str, object]] = []
    for trial in trials:
        status = text(trial.get("status"), "status")
        require(status in STATUSES, "status", "unknown outcome")
        coverage[status] += 1
        slot = obj(trial["slot"])
        validate_observations(
            obj(trial["observations"]), integer(slot["size"], "size"), status == "ok"
        )
    profile = obj(plan.wire()["profile"])
    for size in items(profile["training_sizes"]):
        selected = [
            trial
            for trial in trials
            if obj(trial["slot"])["size"] == size and trial["status"] == "ok"
        ]
        ids = [text(obj(t["slot"])["trial_id"], "trial_id") for t in selected]
        training: list[float] = []
        prediction: list[float] = []
        accuracy: list[float] = []
        losses: list[float] = []
        for trial in selected:
            observation = obj(trial["observations"])
            training.append(
                sum(number(obj(e)["seconds"], "seconds") for e in items(observation["epochs"]))
            )
            prediction.append(
                median(number(s, "seconds") for s in items(observation["prediction_seconds"]))
            )
            accuracy.append(
                number(obj(observation["final_held_out_quality"])["accuracy"], "accuracy")
            )
            losses.append(number(obj(observation["final_held_out_quality"])["loss"], "loss"))
        groups.append(
            {
                "training_size": size,
                "training_seconds": statistic(training, ids),
                "prediction_trial_median_seconds": statistic(prediction, ids),
                "held_out_accuracy": statistic(accuracy, ids),
                "held_out_loss": statistic(losses, ids),
            }
        )
    return {
        "format": "torch-cnn-summary-1",
        "plan": plan.wire(),
        "coverage": coverage,
        "trials": trials,
        "groups": groups,
        "context": read_json(folder / "context.json")
        if (folder / "context.json").exists()
        else None,
        "datasets": read_json(folder / "datasets.json")
        if (folder / "datasets.json").exists()
        else None,
    }


def markdown(summary: dict[str, object]) -> str:
    plan = obj(summary["plan"])
    question = text(obj(plan["profile"])["question"], "question").replace("\n", " ")
    lines = [
        "# Synthetic CPU CNN experiment",
        "",
        question,
        "",
        "Controlled synthetic classification; not evidence of real-world image-model performance.",
        "",
        "Varied: training image count. Fixed: 16×16 images, 50 parameters, float32 CPU, SGD 0.1, 100 epochs, batch 32.",
        "Trials reset models/optimizers; training data are shared. Epochs and five prediction samples are not independent trials.",
        "Training seconds sum epoch loops; stage wall time also includes checks/checkpoints. Prediction times exclude quality evaluation.",
        "",
        "| Trial | Status | Training seconds | Prediction median seconds | Held-out accuracy | Quality |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for raw in items(summary["trials"]):
        trial = obj(raw)
        slot = obj(trial["slot"])
        observation = obj(trial["observations"])
        values = ["—", "—", "—", "not measured"]
        if trial["status"] == "ok":
            training = sum(
                number(obj(e)["seconds"], "seconds") for e in items(observation["epochs"])
            )
            prediction = median(
                number(s, "seconds") for s in items(observation["prediction_seconds"])
            )
            accuracy = number(obj(observation["final_held_out_quality"])["accuracy"], "accuracy")
            values = [
                f"{training:.6f}",
                f"{prediction:.6f}",
                f"{accuracy:.4f}",
                "passed" if observation["quality_pass"] else "warning: below gate",
            ]
        lines.append(f"| {slot['trial_id']} | {trial['status']} | " + " | ".join(values) + " |")
        if trial.get("reason"):
            lines.extend(["", f"{slot['trial_id']}: {trial['reason']}", ""])
    lines.extend(
        [
            "",
            "## Summary populations",
            "",
            "Each statistic summarizes the listed successful trial IDs within one size. Sample SD uses n−1 and is absent for n<2. Failed/incomplete trials are excluded with outcomes retained. Low-quality finite trials remain included.",
            "",
            "```json",
            json.dumps(summary["groups"], indent=2),
            "```",
            "",
            "Requested runtime threads are not a limit on all OS/library threads. Host architecture, runtime, background load and emulation can affect results. No cross-workload score or ranking is computed.",
        ]
    )
    return "\n".join(lines) + "\n"


def export(folder: Path, destination: Path) -> dict[str, object]:
    summary = summarize(folder)
    md = markdown(summary)
    destination.mkdir(parents=True, exist_ok=False)
    save_result_json(summary, destination / "summary.json")
    (destination / "report.md").write_text(md, encoding="utf-8")
    details = html.escape(json.dumps(summary, indent=2))
    bars: list[str] = []
    values: list[tuple[str, float]] = []
    for raw in items(summary["trials"]):
        trial = obj(raw)
        if trial["status"] == "ok":
            obs = obj(trial["observations"])
            values.append(
                (
                    text(obj(trial["slot"])["trial_id"], "trial_id"),
                    sum(number(obj(e)["seconds"], "seconds") for e in items(obs["epochs"])),
                )
            )
    maximum = max((v for _, v in values), default=1) or 1
    for label, seconds in values:
        bars.append(
            f'<div>{html.escape(label)}: {seconds:.6f} seconds <meter min="0" max="{maximum}" value="{seconds}" aria-label="{html.escape(label)} training seconds"></meter></div>'
        )
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Synthetic CPU CNN report</title><style>body{font:16px system-ui;max-width:1050px;margin:2em auto;padding:1em}pre{white-space:pre-wrap;overflow-wrap:anywhere}meter{width:40%}summary{cursor:pointer}button{padding:.6em}</style><h1>Synthetic CPU CNN report</h1><p>Proof of concept: these observations are not a validated hardware benchmark.</p><p>Individual training observations (seconds). Missing outcomes have no bar.</p>'
        + "".join(bars)
        + "<details open><summary>Readable report and trial outcomes</summary><pre>"
        + html.escape(md)
        + "</pre></details><details><summary>Exact configuration, context, epoch observations and raw samples</summary><pre>"
        + details
        + "</pre></details></html>"
    )
    (destination / "report.html").write_text(page, encoding="utf-8")
    return summary
