"""Actual tiny CPU correctness tests; no performance thresholds or hardware claims."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from hardware_benchmark.benchmarks.cnn import forward, initialize, loss_gradient, train
from hardware_benchmark.datasets.cnn import fingerprint, generate
from hardware_benchmark.experiments.cnn_plan import parse_plan, preview, read_json


def plan_value() -> dict[str, object]:
    return {
        "format": "cnn-plan-1",
        "question": "Can the fixed recipe learn line orientation?",
        "varied_axes": [],
        "trials": 2,
        "cases": [
            {
                "name": "tiny",
                "config": {
                    "rows": 8,
                    "columns": 8,
                    "examples": 32,
                    "evaluation_examples": 32,
                    "seed": 42,
                    "model_seed": 7,
                    "epochs": 20,
                    "batch_size": 8,
                    "learning_rate": 0.5,
                },
            }
        ],
    }


def test_generated_prefix_and_split_identity() -> None:
    x, y = generate(16, 8, 10, 42, 0)
    larger, labels = generate(32, 8, 10, 42, 0)
    evaluation, _ = generate(16, 8, 10, 42, 1)
    np.testing.assert_array_equal(x, larger[:16])
    np.testing.assert_array_equal(y, labels[:16])
    assert fingerprint(x) != fingerprint(evaluation)
    assert not any(np.array_equal(a, b) for a in x for b in evaluation)
    assert fingerprint(x) == fingerprint(generate(16, 8, 10, 42, 0)[0])
    assert x.dtype == np.float64 and x.flags.c_contiguous


def test_convolution_matches_independent_scalar_reference() -> None:
    x, _ = generate(8, 6, 7, 1, 0)
    model = initialize(7)
    actual = forward(model, x)[1]
    for sample in range(len(x)):
        for channel in range(4):
            for row in range(4):
                for column in range(5):
                    expected = (
                        sum(
                            float(x[sample, row + i, column + j])
                            * float(model.kernel[channel, i, j])
                            for i in range(3)
                            for j in range(3)
                        )
                        + model.bias[channel]
                    )
                    assert actual[sample, channel, row, column] == pytest.approx(
                        expected, abs=1e-12
                    )


def test_every_parameter_gradient_matches_central_difference() -> None:
    x, y = generate(8, 6, 7, 2, 0)
    model = initialize(7)
    _, gradients = loss_gradient(model, x, y)
    epsilon = 1e-6
    for weights, gradient in zip(model.arrays(), gradients.arrays(), strict=True):
        for index in np.ndindex(weights.shape):
            original = float(weights[index])
            weights[index] = original + epsilon
            plus = loss_gradient(model, x, y)[0]
            weights[index] = original - epsilon
            minus = loss_gradient(model, x, y)[0]
            weights[index] = original
            assert float(gradient[index]) == pytest.approx(
                (plus - minus) / (2 * epsilon), abs=1e-7, rel=1e-4
            )


def test_training_learns_and_trials_reset() -> None:
    config = parse_plan(plan_value()).cases[0].config
    x, y = generate(32, 8, 8, 42, 0)
    evaluation, labels = generate(32, 8, 8, 42, 1)
    before = fingerprint(x)
    first: dict[str, object] = {}
    repeated: dict[str, object] = {}
    independent: dict[str, object] = {}
    train(config, 0, x, y, evaluation, labels, first)
    train(config, 0, x, y, evaluation, labels, repeated)
    train(config, 1, x, y, evaluation, labels, independent)
    assert first["final_model_sha256"] == repeated["final_model_sha256"]
    assert first["initial_model_sha256"] != independent["initial_model_sha256"]
    assert first["accuracy"] == 1.0
    assert float(str(first["train_loss"])) < float(str(first["initial_train_loss"]))
    assert first["completed_updates"] == 80
    assert fingerprint(x) == before


@pytest.mark.parametrize("bad", [True, 0, -1, 1.5, 33, float("inf")])
def test_plan_rejects_bad_dimensions(bad: object) -> None:
    value = plan_value()
    from hardware_benchmark.reports.cnn import items, mapping

    mapping(mapping(items(value["cases"])[0])["config"])["rows"] = bad
    with pytest.raises(ValueError):
        parse_plan(value)


def test_plan_bounds_axes_and_unknown_fields() -> None:
    from hardware_benchmark.reports.cnn import items, mapping

    for key, value in (("trials", 4), ("format", "cnn-plan-2"), ("varied_axes", ["rows"])):
        plan = plan_value()
        plan[key] = value
        with pytest.raises(ValueError):
            parse_plan(plan)
    plan = plan_value()
    cases = items(plan["cases"])
    second = deepcopy(mapping(cases[0]))
    second["name"] = "second"
    mapping(second["config"])["rows"] = 10
    cases.append(second)
    with pytest.raises(ValueError, match="varied_axes"):
        parse_plan(plan)
    plan["varied_axes"] = ["rows"]
    assert preview(parse_plan(plan))["trial_count"] == 4
    mapping(second["config"])["target"] = "gpu"
    with pytest.raises(ValueError):
        parse_plan(plan)


@pytest.mark.parametrize("source", ['{"format":1,"format":2}', '{"x":NaN}', "[" * 40 + "]" * 40])
def test_bounded_json_rejects_ambiguous_inputs(tmp_path: Path, source: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)


def test_work_budget_rejection_and_preview_is_pure() -> None:
    from hardware_benchmark.reports.cnn import items, mapping

    value = plan_value()
    config = mapping(mapping(items(value["cases"])[0])["config"])
    config.update(rows=32, columns=32, examples=256, epochs=30)
    with pytest.raises(ValueError, match="work estimate"):
        parse_plan(value)


def test_file_byte_limit(tmp_path: Path) -> None:
    path = tmp_path / "too-large.json"
    path.write_bytes(b" " * 1_048_577)
    with pytest.raises(ValueError, match="1 MiB"):
        read_json(path)


def test_timing_counts_and_partial_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    from hardware_benchmark.benchmarks import cnn as workload
    from hardware_benchmark.reports.cnn import items, mapping

    value = plan_value()
    config_value = mapping(mapping(items(value["cases"])[0])["config"])
    config_value.update(epochs=2, batch_size=7)
    config = parse_plan(value).cases[0].config
    ticks = iter(float(index) for index in range(100))
    monkeypatch.setattr(workload, "perf_counter", lambda: next(ticks))
    x, y = generate(32, 8, 8, 42, 0)
    evaluation, labels = generate(32, 8, 8, 42, 1)
    progress: dict[str, object] = {}
    train(config, 0, x, y, evaluation, labels, progress)
    assert progress["completed_updates"] == 10  # Includes the four-image tail each epoch.
    assert progress["initialize_seconds"] == 1.0
    assert progress["epoch_seconds"] == [1.0, 1.0]
    assert progress["evaluate_seconds"] == 1.0
    assert progress["prediction_seconds"] == [1.0, 1.0, 1.0]
