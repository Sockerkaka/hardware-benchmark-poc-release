"""Lazy typed port for the fixed optional PyTorch CPU workload."""

import importlib
from collections.abc import Iterable
from contextlib import AbstractContextManager
from importlib.metadata import version
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray


class Tensor(Protocol):
    def __getitem__(self, key: object) -> "Tensor": ...
    def mean(self) -> "Tensor": ...
    def backward(self) -> None: ...
    def item(self) -> float: ...
    def detach(self) -> "Tensor": ...
    def numpy(self) -> object: ...
    def copy_(self, source: "Tensor") -> "Tensor": ...
    def zero_(self) -> "Tensor": ...


class Parameter(Tensor, Protocol):
    grad: Tensor | None


class Model(Protocol):
    weight: Tensor
    bias: Tensor

    def __call__(self, inputs: Tensor) -> Tensor: ...
    def __getitem__(self, index: int) -> "Model": ...
    def parameters(self) -> Iterable[Parameter]: ...
    def train(self) -> "Model": ...
    def eval(self) -> "Model": ...


class Loss(Protocol):
    def __call__(self, logits: Tensor, labels: Tensor) -> Tensor: ...


class Neural(Protocol):
    def Conv2d(self, inputs: int, outputs: int, kernel: int) -> Model: ...
    def ReLU(self) -> Model: ...
    def AdaptiveAvgPool2d(self, size: int) -> Model: ...
    def Flatten(self) -> Model: ...
    def Linear(self, inputs: int, outputs: int) -> Model: ...
    def Sequential(self, *modules: Model) -> Model: ...
    def CrossEntropyLoss(self) -> Loss: ...


class Optimizer(Protocol):
    def zero_grad(self, *, set_to_none: bool) -> None: ...
    def step(self) -> None: ...


class Optimizers(Protocol):
    def SGD(
        self,
        parameters: Iterable[Parameter],
        *,
        lr: float,
        momentum: int,
        weight_decay: int,
        nesterov: bool,
        foreach: bool,
        fused: bool,
    ) -> Optimizer: ...


class BackendSettings(Protocol):
    fp32_precision: str


class BuildConfiguration(Protocol):
    def show(self) -> str: ...


class Torch(Protocol):
    backends: BackendSettings
    __config__: BuildConfiguration

    def set_float32_matmul_precision(self, precision: str) -> None: ...

    nn: Neural
    optim: Optimizers

    def from_numpy(self, array: NDArray[np.float32] | NDArray[np.int64]) -> Tensor: ...
    def no_grad(self) -> AbstractContextManager[object]: ...
    def inference_mode(self) -> AbstractContextManager[object]: ...
    def set_num_threads(self, count: int) -> None: ...
    def set_num_interop_threads(self, count: int) -> None: ...
    def get_num_threads(self) -> int: ...
    def get_num_interop_threads(self) -> int: ...
    def use_deterministic_algorithms(self, mode: bool) -> None: ...


def load() -> Torch:
    if version("torch") != "2.14.1+cpu" or np.__version__ != "2.5.4":
        raise ImportError(
            "CNN requires torch==2.14.1+cpu and numpy==2.5.4 in an isolated environment"
        )
    module = importlib.import_module("torch")
    # The exact qualified dependency implements this deliberately narrow runtime port.
    runtime = cast(Torch, module)
    runtime.set_num_threads(1)
    runtime.set_num_interop_threads(1)
    runtime.use_deterministic_algorithms(True)
    runtime.set_float32_matmul_precision("highest")
    runtime.backends.fp32_precision = "ieee"
    if (runtime.get_num_threads(), runtime.get_num_interop_threads()) != (1, 1):
        raise RuntimeError("CNN thread request could not be established")
    return runtime


def array(tensor: Tensor) -> NDArray[np.float32]:
    value = tensor.detach().numpy()
    if not isinstance(value, np.ndarray):
        raise TypeError("CPU CNN runtime returned a non-array")
    checked = cast(NDArray[np.generic], value)
    if checked.dtype != np.dtype("float32"):
        raise TypeError("CPU CNN runtime returned an unexpected array type")
    return cast(NDArray[np.float32], value)
