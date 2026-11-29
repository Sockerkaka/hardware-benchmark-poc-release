"""Shared immutable display types for RF and CNN evidence adapters.

The families retain their own validation, work definitions and quality semantics.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Metric:
    value: float
    unit: str
    boundary: str


@dataclass(frozen=True, slots=True)
class Statistics:
    trial_ids: tuple[str, ...]
    n: int
    mean: float | None
    median: float | None
    minimum: float | None
    maximum: float | None
    sample_sd: float | None
    unit: str
    boundary: str
