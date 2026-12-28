"""Training settings, read from a TOML file."""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainConfig:
    model: str
    model_args: dict[str, Any] = field(default_factory=dict)

    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 5e-4
    final_learning_rate: float = 1e-6
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999

    # Weight of the downscaling-consistency term ("alpha" in the original report).
    consistency_weight: float = 0.0

    dihedral_aug: bool = True
    redegrade_prob: float = 0.5
    crop_size: int = 96

    eval_every: int = 1
    seed: int = 0

    @classmethod
    def from_toml(cls, path: Path | str, overrides: Sequence[str] = ()) -> TrainConfig:
        """Read a config file, then apply overrides such as `epochs=40` or `model_args.blocks=16`."""
        with Path(path).open("rb") as f:
            values = tomllib.load(f)
        changes = tomllib.loads("\n".join(overrides))
        model_args = values.get("model_args", {}) | changes.get("model_args", {})
        values |= changes | {"model_args": model_args}
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
        return cls(**values)
