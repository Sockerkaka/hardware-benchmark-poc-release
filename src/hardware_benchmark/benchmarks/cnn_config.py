"""Immutable configuration of the bounded CNN workload (no orchestration imports)."""

from dataclasses import dataclass

FIELDS = {
    "rows",
    "columns",
    "examples",
    "evaluation_examples",
    "seed",
    "model_seed",
    "epochs",
    "batch_size",
    "learning_rate",
}


@dataclass(frozen=True)
class Config:
    rows: int
    columns: int
    examples: int
    evaluation_examples: int
    seed: int
    model_seed: int
    epochs: int
    batch_size: int
    learning_rate: float

    def to_dict(self) -> dict[str, object]:
        return {
            "rows": self.rows,
            "columns": self.columns,
            "examples": self.examples,
            "evaluation_examples": self.evaluation_examples,
            "seed": self.seed,
            "model_seed": self.model_seed,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
        }
