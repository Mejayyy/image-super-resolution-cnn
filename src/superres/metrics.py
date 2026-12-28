"""Per-image MSE, PSNR and SSIM on 8-bit RGB images."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def to_uint8(x: Tensor) -> Tensor:
    """Convert a [0, 1] float image to the 8-bit values that would be saved or submitted."""
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)


def mse(a: Tensor, b: Tensor) -> Tensor:
    return (a.float() - b.float()).square().flatten(1).mean(1)


def psnr(a: Tensor, b: Tensor) -> Tensor:
    return 10 * torch.log10(255**2 / mse(a, b))


def ssim(a: Tensor, b: Tensor, window: int = 11, sigma: float = 1.5) -> Tensor:
    """SSIM with a Gaussian window over positions that fit inside the image (Wang et al., 2004)."""
    a, b = a.float() / 255, b.float() / 255
    channels = a.shape[1]
    x = torch.arange(window, dtype=torch.float32, device=a.device) - window // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    row = g.view(1, 1, 1, -1).expand(channels, 1, 1, window)
    col = g.view(1, 1, -1, 1).expand(channels, 1, window, 1)

    def blur(t: Tensor) -> Tensor:
        return F.conv2d(F.conv2d(t, row, groups=channels), col, groups=channels)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return score.flatten(1).mean(1)


def score_images(sr: Tensor, hr: Tensor, batch_size: int = 250) -> dict[str, float]:
    """Average each metric over a set of uint8 images."""
    if sr.dtype != torch.uint8 or hr.dtype != torch.uint8:
        raise TypeError("metrics are defined on uint8 images, call to_uint8 first")
    metrics = {"mse": mse, "psnr": psnr, "ssim": ssim}
    parts = list(zip(sr.split(batch_size), hr.split(batch_size), strict=True))
    return {name: torch.cat([f(a, b) for a, b in parts]).mean().item() for name, f in metrics.items()}
