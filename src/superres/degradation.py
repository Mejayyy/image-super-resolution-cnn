"""How the low-resolution images were made, and what knowing it makes possible.

The competition does not document its downscaling. Comparing candidate operators on the
training pairs, and solving for the kernel directly, both identify anti-aliased bicubic
interpolation (Keys kernel, a = -0.5). `degrade` reproduces it, so new training pairs can be
generated from any high-resolution crop.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

SCALE = 4


def quantize(x: Tensor) -> Tensor:
    """Clamp to [0, 1] and round to the 256 levels an 8-bit image can hold."""
    return (x.clamp(0, 1) * 255).round() / 255


def degrade(hr: Tensor, scale: int = SCALE) -> Tensor:
    """Downscale a float (N, C, H, W) batch the way the competition did."""
    h, w = hr.shape[-2:]
    if h % scale or w % scale:
        raise ValueError(f"image size {h}x{w} is not a multiple of {scale}")
    return F.interpolate(
        hr, size=(h // scale, w // scale), mode="bicubic", antialias=True, align_corners=False
    )


def back_project(sr: Tensor, lr: Tensor, iterations: int = 1) -> Tensor:
    """Push `sr` towards images that downscale exactly to `lr` (Irani & Peleg, 1991)."""
    for _ in range(iterations):
        error = lr - degrade(sr)
        sr = sr + F.interpolate(error, size=sr.shape[-2:], mode="bicubic", align_corners=False)
    return sr


def consistency_error(sr: Tensor, lr: Tensor, batch_size: int = 250) -> float:
    """MSE between the inputs and the outputs downscaled again, for uint8 images."""
    errors = []
    for sr_part, lr_part in zip(sr.split(batch_size), lr.split(batch_size), strict=True):
        again = degrade(sr_part.float()).round().clamp(0, 255)
        errors.append((again - lr_part.float()).square().flatten(1).mean(1))
    return torch.cat(errors).mean().item()


def _pool(first: str, second: str) -> Callable[[Tensor], Tensor]:
    ops = {"max": F.max_pool2d, "avg": F.avg_pool2d}
    return lambda x: ops[second](ops[first](x, 2), 2)


def _pillow(resample: Image.Resampling) -> Callable[[Tensor], Tensor]:
    def apply(x: Tensor) -> Tensor:
        size = (x.shape[-1] // SCALE, x.shape[-2] // SCALE)
        images = x.byte().permute(0, 2, 3, 1).cpu().numpy()
        small = np.stack([np.asarray(Image.fromarray(im).resize(size, resample)) for im in images])
        return torch.from_numpy(small).permute(0, 3, 1, 2).to(x)

    return apply


# Candidates take and return values in [0, 255]. The first four are the ones from the original report.
CANDIDATES: dict[str, Callable[[Tensor], Tensor]] = {
    "max pool, max pool": _pool("max", "max"),
    "avg pool, max pool": _pool("avg", "max"),
    "max pool, avg pool": _pool("max", "avg"),
    "avg pool 4x4": _pool("avg", "avg"),
    "nearest": _pillow(Image.Resampling.NEAREST),
    "bicubic, no anti-aliasing": lambda x: F.interpolate(x, scale_factor=1 / SCALE, mode="bicubic"),
    "bilinear, anti-aliased": _pillow(Image.Resampling.BILINEAR),
    "Hamming, anti-aliased": _pillow(Image.Resampling.HAMMING),
    "Lanczos, anti-aliased": _pillow(Image.Resampling.LANCZOS),
    "bicubic, anti-aliased": degrade,
}


def compare_candidates(lr: Tensor, hr: Tensor) -> list[dict]:
    """Score every candidate on uint8 pairs, best first."""
    results = []
    for name, operator in CANDIDATES.items():
        error = operator(hr.float()).round().clamp(0, 255) - lr.float()
        results.append(
            {
                "operator": name,
                "mse": error.square().mean().item(),
                "exact_pixels": (error == 0).double().mean().item(),
            }
        )
    return sorted(results, key=lambda r: r["mse"])


def bicubic_kernel(taps: int = 20, a: float = -0.5, scale: int = SCALE) -> Tensor:
    """1-D Keys kernel stretched by `scale`, which is what anti-aliased bicubic applies per axis."""
    x = ((torch.arange(taps, dtype=torch.float64) - (taps - 1) / 2) / scale).abs()
    inner = (a + 2) * x**3 - (a + 3) * x**2 + 1
    outer = a * (x**3 - 5 * x**2 + 8 * x - 4)
    kernel = torch.where(x <= 1, inner, torch.where(x < 2, outer, torch.zeros_like(x)))
    return kernel / kernel.sum()


def estimate_kernel(lr: Tensor, hr: Tensor, taps: int = 20, chunk: int = 25) -> Tensor:
    """Least-squares estimate of the (taps x taps) downscaling kernel, assuming nothing about it.

    Each low-resolution pixel gives one linear equation in the kernel weights. Pixels whose
    support crosses the image border are left out.
    """
    if (taps - SCALE) % (2 * SCALE):
        raise ValueError(f"taps must equal {SCALE} plus a multiple of {2 * SCALE}")
    skip = (taps - SCALE) // (2 * SCALE)
    normal = torch.zeros(taps**2, taps**2, dtype=torch.float64)
    moment = torch.zeros(taps**2, dtype=torch.float64)
    for lr_part, hr_part in zip(lr.split(chunk), hr.split(chunk), strict=True):
        planes = hr_part.double().flatten(0, 1).unsqueeze(1)
        design = F.unfold(planes, taps, stride=SCALE).transpose(1, 2).reshape(-1, taps**2)
        target = lr_part.double().flatten(0, 1)[:, skip:-skip, skip:-skip].reshape(-1)
        normal += design.T @ design
        moment += design.T @ target
    ridge = 1e-3 * torch.eye(taps**2, dtype=torch.float64)
    return torch.linalg.solve(normal + ridge, moment).reshape(taps, taps)
