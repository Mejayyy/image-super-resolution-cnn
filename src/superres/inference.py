"""Running a trained network: batching, mixed precision, self-ensembling and tiling."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from .data import dihedral, undo_dihedral
from .degradation import SCALE, back_project
from .metrics import to_uint8

Upscaler = Callable[[Tensor], Tensor]


def bicubic(lr: Tensor) -> Tensor:
    return F.interpolate(lr, scale_factor=SCALE, mode="bicubic", align_corners=False)


def iterative_back_projection(lr: Tensor, iterations: int = 30) -> Tensor:
    """Learning-free baseline that only uses the recovered downscaling kernel."""
    return back_project(bicubic(lr), lr, iterations)


def self_ensemble(model: Upscaler) -> Upscaler:
    """Average the predictions for the 8 flips and rotations of the input."""

    def upscale(lr: Tensor) -> Tensor:
        return torch.stack([undo_dihedral(model(dihedral(lr, k)), k) for k in range(8)]).mean(0)

    return upscale


def _autocast(device: torch.device) -> torch.autocast:
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


@torch.inference_mode()
def super_resolve(model: Upscaler, lr: Tensor, batch_size: int = 64) -> Tensor:
    """Upscale a uint8 (N, 3, H, W) tensor and return uint8 images."""
    outputs = []
    for batch in lr.split(batch_size):
        with _autocast(lr.device):
            sr = model(batch.float() / 255)
        outputs.append(to_uint8(sr.float()))
    return torch.cat(outputs)


def super_resolve_tiled(model: Upscaler, lr: Tensor, tile: int = 96, overlap: int = 12) -> Tensor:
    """Upscale large images piece by piece so memory use stays bounded.

    Each tile is predicted with `overlap` extra pixels of context per side, which are cropped away.
    """
    height, width = lr.shape[-2:]
    if max(height, width) <= tile + 2 * overlap:
        return super_resolve(model, lr)
    result = lr.new_zeros(*lr.shape[:-2], height * SCALE, width * SCALE)
    for top in range(0, height, tile):
        for left in range(0, width, tile):
            bottom, right = min(top + tile, height), min(left + tile, width)
            y0, x0 = max(top - overlap, 0), max(left - overlap, 0)
            sr = super_resolve(model, lr[..., y0 : bottom + overlap, x0 : right + overlap])
            result[..., top * SCALE : bottom * SCALE, left * SCALE : right * SCALE] = sr[
                ...,
                (top - y0) * SCALE : (bottom - y0) * SCALE,
                (left - x0) * SCALE : (right - x0) * SCALE,
            ]
    return result
