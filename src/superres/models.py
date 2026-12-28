"""SRCNN, ESPCN and RDN.

Every network maps an RGB batch in [0, 1] of shape (N, 3, H, W) to (N, 3, s*H, s*W).
They are fully convolutional, so any input size works.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh}


def _conv_stack(widths: Sequence[int], kernels: Sequence[int], activation: str) -> nn.Sequential:
    """Size-preserving convolutions with an activation after every layer but the last."""
    if len(widths) != len(kernels) + 1:
        raise ValueError(f"{len(kernels)} kernels need {len(kernels) + 1} widths, got {len(widths)}")
    layers: list[nn.Module] = []
    for c_in, c_out, k in zip(widths[:-1], widths[1:], kernels, strict=True):
        layers += [nn.Conv2d(c_in, c_out, k, padding=k // 2), ACTIVATIONS[activation]()]
    return nn.Sequential(*layers[:-1])


class SRCNN(nn.Module):
    """Upscale with bicubic interpolation, then refine at full resolution (Dong et al., 2015)."""

    def __init__(
        self,
        channels: Sequence[int] = (128, 32),
        kernels: Sequence[int] = (5, 1, 5),
        activation: str = "relu",
        scale: int = 4,
    ):
        super().__init__()
        self.scale = scale
        self.body = _conv_stack((3, *channels, 3), kernels, activation)

    def forward(self, lr: Tensor) -> Tensor:
        upscaled = F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return self.body(upscaled.clamp(0, 1))


class ESPCN(nn.Module):
    """Extract features at low resolution, upscale once with sub-pixel convolution (Shi et al., 2016)."""

    def __init__(
        self,
        channels: Sequence[int] = (128, 64, 32),
        kernels: Sequence[int] = (7, 5, 3, 3),
        activation: str = "relu",
        scale: int = 4,
    ):
        super().__init__()
        self.scale = scale
        self.body = _conv_stack((3, *channels, 3 * scale**2), kernels, activation)

    def forward(self, lr: Tensor) -> Tensor:
        return F.pixel_shuffle(self.body(lr), self.scale)


class DenseLayer(nn.Module):
    """3x3 convolution whose output is concatenated to its input."""

    def __init__(self, in_channels: int, growth: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, growth, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat((x, F.relu(self.conv(x))), dim=1)


class ResidualDenseBlock(nn.Module):
    """Dense layers, 1x1 local feature fusion and a local residual connection."""

    def __init__(self, features: int, growth: int, layers: int):
        super().__init__()
        self.layers = nn.Sequential(*(DenseLayer(features + i * growth, growth) for i in range(layers)))
        self.lff = nn.Conv2d(features + layers * growth, features, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.lff(self.layers(x))


class RDN(nn.Module):
    """Residual Dense Network (Zhang et al., 2018).

    Args:
        features: channels carried between blocks (G0 in the paper).
        growth: channels added by each dense layer (G).
        blocks: number of residual dense blocks (D).
        layers: dense layers per block (C).
    """

    def __init__(
        self, features: int = 64, growth: int = 64, blocks: int = 6, layers: int = 6, scale: int = 4
    ):
        super().__init__()
        self.sfe1 = nn.Conv2d(3, features, 3, padding=1)
        self.sfe2 = nn.Conv2d(features, features, 3, padding=1)
        self.rdbs = nn.ModuleList(ResidualDenseBlock(features, growth, layers) for _ in range(blocks))
        self.gff = nn.Sequential(
            nn.Conv2d(blocks * features, features, 1),
            nn.Conv2d(features, features, 3, padding=1),
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(features, features * scale**2, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.Conv2d(features, 3, 3, padding=1),
        )

    def forward(self, lr: Tensor) -> Tensor:
        shallow = self.sfe1(lr)
        x = self.sfe2(shallow)
        block_outputs = []
        for block in self.rdbs:
            x = block(x)
            block_outputs.append(x)
        fused = self.gff(torch.cat(block_outputs, dim=1))
        return self.upsample(fused + shallow)


MODELS: dict[str, type[nn.Module]] = {"srcnn": SRCNN, "espcn": ESPCN, "rdn": RDN}


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, expected one of {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model: nn.Module, size: int = 32) -> int:
    """Multiply-accumulate operations of the convolutions for one (size x size) input."""
    total = 0

    def add(module: nn.Conv2d, _, output: Tensor) -> None:
        nonlocal total
        total += output.shape[-2:].numel() * module.weight.numel()

    hooks = [m.register_forward_hook(add) for m in model.modules() if isinstance(m, nn.Conv2d)]
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, size, size, device=next(model.parameters()).device))
    finally:
        for hook in hooks:
            hook.remove()
    return total


def save_model(path: Path | str, model: nn.Module, name: str, model_args: dict, metrics: dict) -> None:
    """Store weights with everything needed to rebuild the network."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model": name, "model_args": model_args, "metrics": metrics, "state_dict": state}, path)


def load_model(path: Path | str, device: torch.device | str = "cpu") -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model"], **checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
