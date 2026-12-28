"""Loading the competition images and drawing augmented training batches."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from .degradation import SCALE, degrade, quantize

# split name -> name shared by its CSV file and its image folder
SPLITS = {"train": "train", "validation": "validation", "test": "test_input"}


@dataclass
class ImagePairs:
    """A split held in memory as uint8 (N, 3, H, W) tensors. `hr` is None for the test split."""

    ids: list[str]
    lr: Tensor
    hr: Tensor | None

    def __len__(self) -> int:
        return len(self.ids)

    def to(self, device: torch.device | str) -> ImagePairs:
        return ImagePairs(self.ids, self.lr.to(device), None if self.hr is None else self.hr.to(device))


def read_image(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _read_stack(paths: list[Path], workers: int) -> Tensor:
    with ThreadPoolExecutor(workers) as pool:
        images = np.stack(list(pool.map(read_image, paths)))
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()


def load_split(data_dir: Path | str, split: str, limit: int | None = None, workers: int = 8) -> ImagePairs:
    """Decode one split. `limit` keeps only the first images, for quick experiments."""
    name = SPLITS[split]
    csv_path = Path(data_dir) / f"{name}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"{csv_path} not found, see the Data section of the README")
    with csv_path.open(newline="") as f:
        rows = list(csv.DictReader(f))[:limit]
    folder = Path(data_dir) / name
    lr = _read_stack([folder / row["input_image"] for row in rows], workers)
    hr = None
    if rows and "target_image" in rows[0]:
        hr = _read_stack([folder / row["target_image"] for row in rows], workers)
    return ImagePairs([row["id"] for row in rows], lr, hr)


def dihedral(x: Tensor, k: int) -> Tensor:
    """Apply one of the 8 flips and rotations of the square, k = 0..7 (0 is the identity)."""
    x = x.flip(-1) if k >= 4 else x
    return torch.rot90(x, k % 4, (-2, -1))


def undo_dihedral(x: Tensor, k: int) -> Tensor:
    x = torch.rot90(x, -(k % 4), (-2, -1))
    return x.flip(-1) if k >= 4 else x


def _randint(high: int, count: int, generator: torch.Generator) -> list[int]:
    return torch.randint(high, (count,), generator=generator).tolist()


def random_crop(hr: Tensor, size: int, generator: torch.Generator) -> Tensor:
    """Crop each image at its own offset, which does not have to be a multiple of the scale."""
    n, _, h, w = hr.shape
    tops, lefts = _randint(h - size + 1, n, generator), _randint(w - size + 1, n, generator)
    return torch.stack([im[:, t : t + size, x : x + size] for im, t, x in zip(hr, tops, lefts, strict=True)])


def training_batches(
    pairs: ImagePairs,
    batch_size: int,
    generator: torch.Generator,
    *,
    dihedral_aug: bool = True,
    redegrade_prob: float = 0.0,
    crop_size: int = 96,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Yield one shuffled epoch of (lr, hr) float batches, dropping the last incomplete one.

    With probability `redegrade_prob` a batch is not made of the provided pairs. Its
    high-resolution images are cropped at random offsets and downscaled again with the
    recovered kernel, which gives inputs that do not exist in the dataset.
    """
    if pairs.hr is None:
        raise ValueError("this split has no high-resolution targets")
    if crop_size % SCALE:
        raise ValueError(f"crop_size must be a multiple of {SCALE}")
    order = torch.randperm(len(pairs), generator=generator)
    for start in range(0, len(order) - batch_size + 1, batch_size):
        index = order[start : start + batch_size].to(pairs.lr.device)
        hr = pairs.hr[index].float() / 255
        if torch.rand((), generator=generator).item() < redegrade_prob:
            hr = random_crop(hr, crop_size, generator)
            lr = quantize(degrade(hr))
        else:
            lr = pairs.lr[index].float() / 255
        if dihedral_aug:
            ks = _randint(8, batch_size, generator)
            lr = torch.stack([dihedral(im, k) for im, k in zip(lr, ks, strict=True)])
            hr = torch.stack([dihedral(im, k) for im, k in zip(hr, ks, strict=True)])
        yield lr, hr
