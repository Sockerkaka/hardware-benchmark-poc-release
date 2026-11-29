"""Reproducible balanced noisy horizontal/vertical line images, recipe lines-1."""

import hashlib
import json

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[np.float64]
type Labels = NDArray[np.int64]
RECIPE = "lines-1"


def fingerprint(array: Array | Labels) -> str:
    canonical = array.astype(array.dtype.newbyteorder("<"), copy=False)
    header = json.dumps(
        {"shape": list(array.shape), "dtype": canonical.dtype.str},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(header.encode("ascii") + b"\n" + canonical.tobytes()).hexdigest()


def generate(count: int, rows: int, columns: int, seed: int, split: int) -> tuple[Array, Labels]:
    """Streams 0/1 identify train/evaluation; each image has its own deterministic stream.

    Counts share prefixes at a fixed shape. Different shapes are different tasks/bytes.
    Labels alternate 0 horizontal / 1 vertical; noise is uniform [-0.1, 0.1).
    """
    if (
        type(count) is not int
        or not 8 <= count <= 256
        or count % 2
        or type(rows) is not int
        or not 6 <= rows <= 32
        or type(columns) is not int
        or not 6 <= columns <= 32
        or type(seed) is not int
        or not 0 <= seed <= 2**32 - 4
        or type(split) is not int
        or split not in (0, 1)
    ):
        raise ValueError("Invalid bounded CNN dataset specification")
    x = np.empty((count, rows, columns), dtype=np.float64)
    y = (np.arange(count) % 2).astype(np.int64)
    for index in range(count):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, split, index])))
        x[index] = rng.uniform(-0.1, 0.1, (rows, columns))
        if y[index] == 0:
            position = int(rng.integers(1, rows - 1))
            x[index, position, :] += 1.0
        else:
            position = int(rng.integers(1, columns - 1))
            x[index, :, position] += 1.0
    return x, y


def describe(x: Array, y: Labels) -> dict[str, object]:
    return {
        "x_sha256": fingerprint(x),
        "y_sha256": fingerprint(y),
        "shape": list(x.shape),
        "bytes": x.nbytes + y.nbytes,
        "class_counts": [int(np.count_nonzero(y == label)) for label in (0, 1)],
    }
