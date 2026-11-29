"""Fixed CPU CNN training; independent trials and subordinate epoch observations."""

import math
from collections.abc import Callable
from time import perf_counter_ns

import numpy as np

from ..datasets.torch_cnn import Images, Labels, digest
from .torch_runtime import Model, Optimizer, Tensor, Torch, array


class Cancelled(RuntimeError):
    """Cancellation acknowledged at a batch boundary."""


def fresh(runtime: Torch, seed: int, ordinal: int) -> tuple[Model, Optimizer]:
    nn = runtime.nn
    model = nn.Sequential(
        nn.Conv2d(1, 4, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2)
    )
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 0, ordinal])))
    with runtime.no_grad():
        model[0].weight.copy_(
            runtime.from_numpy(rng.normal(0, math.sqrt(2 / 9), (4, 1, 3, 3)).astype(np.float32))
        )
        model[0].bias.zero_()
        model[4].weight.copy_(
            runtime.from_numpy(rng.normal(0, math.sqrt(2 / 4), (2, 4)).astype(np.float32))
        )
        model[4].bias.zero_()
    optimizer = runtime.optim.SGD(
        model.parameters(),
        lr=0.1,
        momentum=0,
        weight_decay=0,
        nesterov=False,
        foreach=False,
        fused=False,
    )
    return model, optimizer


def parameter_hashes(model: Model) -> list[str]:
    return [digest(array(parameter)) for parameter in model.parameters()]


def quality(runtime: Torch, model: Model, x: Tensor, y: Tensor, labels: Labels) -> dict[str, float]:
    model.eval()
    with runtime.inference_mode():
        logits = model(x)
        loss = runtime.nn.CrossEntropyLoss()(logits, y).item()
        values = array(logits)
    if not math.isfinite(loss) or not np.isfinite(values).all():
        raise ValueError("Nonfinite quality observations")
    return {
        "loss": loss,
        "accuracy": int(np.count_nonzero(np.argmax(values, axis=1) == labels)) / len(labels),
    }


def train_trial(
    runtime: Torch,
    train_x: Images,
    train_y: Labels,
    held_x: Images,
    held_y: Labels,
    seed: int,
    ordinal: int,
    cancel: Callable[[], bool],
    checkpoint: Callable[[dict[str, object]], None],
) -> dict[str, object]:
    stages: dict[str, float] = {}
    started = perf_counter_ns()
    x, y = runtime.from_numpy(train_x.copy()), runtime.from_numpy(train_y.copy())
    xe, ye = runtime.from_numpy(held_x.copy()), runtime.from_numpy(held_y.copy())
    stages["tensor_copy_seconds"] = (perf_counter_ns() - started) / 1e9
    started = perf_counter_ns()
    warm, warm_opt = fresh(runtime, seed, ordinal)
    loss_fn = runtime.nn.CrossEntropyLoss()
    warm_opt.zero_grad(set_to_none=True)
    loss_fn(warm(x[:32]), y[:32]).backward()
    warm_opt.step()
    del warm, warm_opt
    stages["warmup_seconds"] = (perf_counter_ns() - started) / 1e9
    started = perf_counter_ns()
    model, optimizer = fresh(runtime, seed, ordinal)
    initial_hashes = parameter_hashes(model)
    stages["initialization_seconds"] = (perf_counter_ns() - started) / 1e9
    started = perf_counter_ns()
    initial_train = quality(runtime, model, x, y, train_y)
    initial_held = quality(runtime, model, xe, ye, held_y)
    stages["initial_quality_seconds"] = (perf_counter_ns() - started) / 1e9
    model.train()
    epochs: list[dict[str, object]] = []
    completed_steps = 0
    observations: dict[str, object] = {
        "epochs": epochs,
        "completed_steps": 0,
        "initial_parameters": initial_hashes,
        "initial_training_quality": initial_train,
        "initial_held_out_quality": initial_held,
        "stage_seconds": stages,
    }
    checkpoint(observations)
    stage_start = perf_counter_ns()
    for epoch in range(100):
        start = perf_counter_ns()
        rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence([seed, 1, ordinal, epoch]))
        )
        order = rng.permutation(len(train_y))
        steps = 0
        for offset in range(0, len(train_y), 32):
            if cancel():
                epochs.append(
                    {
                        "epoch": epoch,
                        "seconds": (perf_counter_ns() - start) / 1e9,
                        "steps": steps,
                        "status": "cancelled",
                    }
                )
                observations["completed_steps"] = completed_steps
                checkpoint(observations)
                raise Cancelled("Cancelled at a training batch boundary")
            indices = order[offset : offset + 32]
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(x[indices]), y[indices]).backward()
            optimizer.step()
            steps += 1
            completed_steps += 1
        elapsed = (perf_counter_ns() - start) / 1e9
        epochs.append({"epoch": epoch, "seconds": elapsed, "steps": steps, "status": "ok"})
        observations["completed_steps"] = completed_steps
        checkpoint(observations)
        for parameter in model.parameters():
            if not np.isfinite(array(parameter)).all() or (
                parameter.grad is not None and not np.isfinite(array(parameter.grad)).all()
            ):
                raise ValueError("Nonfinite parameters or gradients at epoch boundary")
    stages["training_wall_seconds"] = (perf_counter_ns() - stage_start) / 1e9
    started = perf_counter_ns()
    final_train = quality(runtime, model, x, y, train_y)
    final_held = quality(runtime, model, xe, ye, held_y)
    stages["final_quality_seconds"] = (perf_counter_ns() - started) / 1e9
    samples: list[float] = []
    with runtime.inference_mode():
        model(xe)
        for _ in range(5):
            if cancel():
                raise Cancelled("Cancelled before a prediction sample")
            started = perf_counter_ns()
            logits = model(xe)
            samples.append((perf_counter_ns() - started) / 1e9)
            if not np.isfinite(array(logits)).all():
                raise ValueError("Nonfinite prediction logits")
    observations.update(
        {
            "final_training_quality": final_train,
            "final_held_out_quality": final_held,
            "final_parameters": parameter_hashes(model),
            "prediction_seconds": samples,
            "quality_pass": final_train["loss"] < initial_train["loss"]
            and final_held["accuracy"] >= 0.75,
        }
    )
    checkpoint(observations)
    return observations
