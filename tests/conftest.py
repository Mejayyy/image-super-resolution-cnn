"""A tiny synthetic dataset in the competition's layout, so tests need neither its data nor a GPU."""

import csv
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from superres.degradation import degrade
from superres.metrics import to_uint8

SIZES = {"train": 24, "validation": 6, "test_input": 3}


def make_images(count: int, size: int, seed: int) -> torch.Tensor:
    """Random images with both smooth areas and fine texture, uint8 (N, 3, size, size)."""
    generator = torch.Generator().manual_seed(seed)
    image = torch.zeros(count, 3, size, size)
    for cells, strength in ((4, 0.6), (16, 0.3), (size, 0.15)):
        noise = torch.rand(count, 3, cells, cells, generator=generator) - 0.5
        image += strength * F.interpolate(noise, size=(size, size), mode="bicubic")
    return to_uint8(image + 0.5)


def save_png(path: Path, image: torch.Tensor) -> None:
    Image.fromarray(image.permute(1, 2, 0).numpy()).save(path)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("data")
    for seed, (split, count) in enumerate(SIZES.items()):
        (root / split).mkdir()
        hr = make_images(count, 128, seed)
        lr = to_uint8(degrade(hr.float() / 255))
        columns = ["id", "input_image"] + (["target_image"] if split != "test_input" else [])
        with (root / f"{split}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            for i in range(count):
                names = [f"input_image{i + 1:05d}.png", f"target_image{i + 1:05d}.png"]
                writer.writerow([i + 1, *names][: len(columns)])
                save_png(root / split / names[0], lr[i])
                if split != "test_input":
                    save_png(root / split / names[1], hr[i])
    return root
