"""Versioned synthetic images; no optional runtime import."""

import hashlib
import json

import numpy as np
from numpy.typing import NDArray

type Images = NDArray[np.float32]
type Labels = NDArray[np.int64]


def generate(seed: int, split: int, count: int) -> tuple[Images, Labels]:
    if not 0 <= seed <= 2147483647 or split not in (0, 3) or count not in (128, 256):
        raise ValueError("Unsupported synthetic-lines-f32-2 dataset request")
    images = np.empty((count, 1, 16, 16), dtype="<f4")
    labels = np.arange(count, dtype="<i8") % 2
    for index in range(count):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, split, index])))
        pixels = rng.uniform(-0.1, 0.1, (16, 16))
        position = int(rng.integers(1, 15))
        if labels[index] == 0:
            pixels[position, :] += 1
        else:
            pixels[:, position] += 1
        images[index, 0] = pixels
    images.flags.writeable = False
    labels.flags.writeable = False
    return images, labels


def digest(array: Images | Labels) -> str:
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(header + b"\n" + array.tobytes(order="C")).hexdigest()
