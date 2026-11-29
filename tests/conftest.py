"""Shared deterministic test fixtures."""

from pathlib import Path

import pytest

ROOT: Path = Path(__file__).resolve().parents[1]


@pytest.fixture
def linux_gpu_sample() -> str:
    return (ROOT / "tests/data/linux_lspci_sample.txt").read_text(encoding="utf-8")
