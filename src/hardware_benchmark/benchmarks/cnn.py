"""Small CPU CNN: valid 3x3 convolution, ReLU, global mean pool, two-class softmax.

Explicit float64 gradients make this a reference NumPy workload, not an optimized
deep-learning framework benchmark. Four filters, biases, and a 4x2 head: 50 parameters.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..datasets.cnn import Array, Labels, fingerprint
from .cnn_config import Config


@dataclass
class Model:
    kernel: Array
    bias: Array
    head: Array
    offset: Array

    def arrays(self) -> tuple[Array, ...]:
        return self.kernel, self.bias, self.head, self.offset


def initialize(seed: int) -> Model:
    rng = np.random.Generator(np.random.PCG64(seed))
    return Model(
        rng.normal(0, np.sqrt(2 / 9), (4, 3, 3)),
        np.zeros(4),
        rng.normal(0, np.sqrt(2 / 4), (4, 2)),
        np.zeros(2),
    )


def forward(model: Model, x: Array) -> tuple[Array, Array, Array]:
    activation = np.zeros((len(x), 4, x.shape[1] - 2, x.shape[2] - 2))
    for row in range(3):
        for column in range(3):
            patch = x[:, row : row + activation.shape[2], column : column + activation.shape[3]]
            activation += patch[:, None] * model.kernel[None, :, row, column, None, None]
    activation += model.bias[None, :, None, None]
    pooled = np.maximum(activation, 0).mean(axis=(2, 3))
    logits = pooled @ model.head + model.offset
    return logits, activation, pooled


def loss_gradient(model: Model, x: Array, y: Labels) -> tuple[float, Model]:
    logits, activation, pooled = forward(model, x)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizer = exponentials.sum(axis=1, keepdims=True)
    loss = float(np.mean(np.log(normalizer[:, 0]) - shifted[np.arange(len(y)), y]))
    derivative = exponentials / normalizer
    derivative[np.arange(len(y)), y] -= 1
    derivative /= len(y)
    head_gradient = pooled.T @ derivative
    offset_gradient = derivative.sum(axis=0)
    pooled_gradient = derivative @ model.head.T
    activation_gradient = pooled_gradient[:, :, None, None] * (activation > 0)
    activation_gradient /= activation.shape[2] * activation.shape[3]
    kernel_gradient = np.zeros_like(model.kernel)
    for row in range(3):
        for column in range(3):
            patch = x[:, row : row + activation.shape[2], column : column + activation.shape[3]]
            kernel_gradient[:, row, column] = (activation_gradient * patch[:, None]).sum(
                axis=(0, 2, 3)
            )
    gradients = Model(
        kernel_gradient, activation_gradient.sum(axis=(0, 2, 3)), head_gradient, offset_gradient
    )
    if not np.isfinite(loss) or any(not np.isfinite(a).all() for a in gradients.arrays()):
        raise FloatingPointError("Nonfinite loss or gradient")
    return loss, gradients


def quality(model: Model, x: Array, y: Labels, batch_size: int) -> tuple[float, float]:
    losses: list[float] = []
    correct = 0
    for start in range(0, len(y), batch_size):
        logits = forward(model, x[start : start + batch_size])[0]
        labels = y[start : start + batch_size]
        shifted = logits - logits.max(axis=1, keepdims=True)
        losses.extend(
            (np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(labels)), labels]).tolist()
        )
        correct += int(np.count_nonzero(logits.argmax(axis=1) == labels))
    loss = float(np.mean(losses))
    if not np.isfinite(loss):
        raise FloatingPointError("Nonfinite quality output")
    return loss, correct / len(y)


def predict(model: Model, x: Array, batch_size: int) -> Labels:
    result = np.empty(len(x), dtype=np.int64)
    for start in range(0, len(x), batch_size):
        logits = forward(model, x[start : start + batch_size])[0]
        if not np.isfinite(logits).all():
            raise FloatingPointError("Nonfinite prediction")
        result[start : start + len(logits)] = logits.argmax(axis=1)
    return result


def train(
    config: Config,
    trial: int,
    x: Array,
    y: Labels,
    evaluation_x: Array,
    evaluation_y: Labels,
    progress: dict[str, object],
) -> None:
    """Fresh model/order per trial. Progress retains completed stages on expected failure."""
    progress["phase"] = "initialize"
    started = perf_counter()
    model = initialize(config.model_seed + trial)
    progress["initial_model_sha256"] = [fingerprint(a) for a in model.arrays()]
    progress["initialize_seconds"] = perf_counter() - started
    progress["phase"] = "initial_quality"
    initial_loss, _ = quality(model, x, y, config.batch_size)
    progress["initial_train_loss"] = initial_loss
    order_rng = np.random.Generator(np.random.PCG64(config.model_seed + trial + 1))
    epoch_seconds: list[float] = []
    progress["epoch_seconds"] = epoch_seconds
    progress["completed_updates"] = 0
    updates = 0
    progress["phase"] = "train"
    for _ in range(config.epochs):
        started = perf_counter()
        order = order_rng.permutation(len(y))
        for start in range(0, len(y), config.batch_size):
            indices = order[start : start + config.batch_size]
            _, gradients = loss_gradient(model, x[indices], y[indices])
            for weights, gradient in zip(model.arrays(), gradients.arrays(), strict=True):
                weights -= config.learning_rate * gradient
            if any(not np.isfinite(a).all() for a in model.arrays()):
                raise FloatingPointError("Nonfinite trained parameters")
            updates += 1
            progress["completed_updates"] = updates
        epoch_seconds.append(perf_counter() - started)
    progress["phase"] = "evaluate"
    started = perf_counter()
    train_loss, train_accuracy = quality(model, x, y, config.batch_size)
    evaluation_loss, accuracy = quality(model, evaluation_x, evaluation_y, config.batch_size)
    progress.update(
        {
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "evaluation_loss": evaluation_loss,
            "accuracy": accuracy,
            "majority_accuracy": 0.5,
            "above_majority": accuracy > 0.5,
            "evaluate_seconds": perf_counter() - started,
        }
    )
    progress["phase"] = "predict"
    reference = predict(model, evaluation_x, config.batch_size)  # one nonmutating warmup
    samples: list[float] = []
    progress["prediction_seconds"] = samples
    for _ in range(3):
        started = perf_counter()
        output = predict(model, evaluation_x, config.batch_size)
        elapsed = perf_counter() - started
        if not np.array_equal(output, reference):
            raise FloatingPointError("Repeated predictions disagree")
        samples.append(elapsed)
    progress["prediction_sha256"] = fingerprint(reference)
    progress["final_model_sha256"] = [fingerprint(a) for a in model.arrays()]
    progress["phase"] = "complete"
