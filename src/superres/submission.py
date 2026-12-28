"""Writing and checking the Kaggle submission file.

One row per image: its id, then the 128 * 128 * 3 pixel values as R, G, B, R, G, B, ... row by row.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor


def _header(values: int) -> list[str]:
    return ["id", *(f"pixel_{i}" for i in range(values))]


def write_submission(path: Path | str, ids: Sequence[str], images: Tensor) -> None:
    if images.dtype != torch.uint8:
        raise TypeError("submission images must be uint8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = images.permute(0, 2, 3, 1).flatten(1).cpu().tolist()
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(_header(len(pixels[0])))
        writer.writerows([image_id, *row] for image_id, row in zip(ids, pixels, strict=True))


def check_submission(path: Path | str, ids: Sequence[str], values: int = 128 * 128 * 3) -> None:
    """Raise ValueError if the file would be rejected."""
    with Path(path).open(newline="") as f:
        reader = csv.reader(f)
        if next(reader) != _header(values):
            raise ValueError(f"header is not id, pixel_0, ..., pixel_{values - 1}")
        found = []
        for row in reader:
            pixels = [int(v) for v in row[1:]]
            if len(pixels) != values or min(pixels) < 0 or max(pixels) > 255:
                raise ValueError(f"row {row[0]} needs {values} integers in 0..255")
            found.append(row[0])
    if found != list(ids):
        raise ValueError(f"found {len(found)} ids that do not match the {len(ids)} test images")
