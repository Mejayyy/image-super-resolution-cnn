"""Draw the README figures from the files in `results/` and, for the image grid, the trained weights.

python scripts/make_figures.py --data-dir data --images 45 567 746 786
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes

from superres.data import load_split
from superres.inference import bicubic, self_ensemble, super_resolve
from superres.metrics import psnr
from superres.models import load_model

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "savefig.dpi": 200,
    }
)


def read_json(name: str):
    return json.loads((ROOT / "results" / name).read_text())


def save(fig: plt.Figure, name: str) -> None:
    path = ROOT / "assets" / name
    path.parent.mkdir(exist_ok=True)
    options = {"pil_kwargs": {"quality": 92}} if path.suffix == ".jpg" else {}
    fig.savefig(path, bbox_inches="tight", facecolor="white", **options)
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT)}")


def dots(ax: Axes, x, y, color: str, **kwargs) -> None:
    """Markers with a thin white ring, so overlapping points stay readable."""
    ax.plot(x, y, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=1.5, **kwargs)


def draw_degradation() -> None:
    """Which operator made the inputs, and the kernel solved from the data."""
    analysis = read_json("degradation.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9), width_ratios=[1.25, 1])

    candidates = analysis["candidates"][::-1]
    highlight = {"bicubic, anti-aliased": BLUE, "avg pool 4x4": ORANGE}
    for i, candidate in enumerate(candidates):
        name, mse = candidate["operator"], candidate["mse"]
        color = highlight.get(name, GRAY)
        dots(left, mse, i, color)
        if name in highlight:
            note = f"{mse:.2f}" + (", assumed at first" if color == ORANGE else "")
            left.annotate(note, (mse, i), (9, 0), textcoords="offset points", va="center")
    left.set_yticks(range(len(candidates)), [c["operator"] for c in candidates], color=INK)
    left.set_xscale("log")
    left.set_xlim(0.08, 5000)
    left.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"])
    left.grid(axis="x", color=GRID, linewidth=0.8)
    left.set_xlabel("MSE against the real low-resolution images (log scale)")
    left.set_title("The inputs were made with anti-aliased bicubic")

    estimated, theory = analysis["estimated_kernel_1d"], analysis["bicubic_kernel_1d"]
    offsets = np.arange(len(estimated)) - (len(estimated) - 1) / 2
    right.axhline(0, color=GRID, linewidth=0.8)
    right.plot(offsets, theory, color=GRAY, linewidth=2, label="bicubic kernel, a = -0.5")
    dots(right, offsets, estimated, BLUE, label="solved from the image pairs")
    right.set_xlabel("offset in high-resolution pixels")
    right.set_ylabel("weight")
    right.set_ylim(-0.05, 0.31)
    right.legend(frameon=False, loc="upper left", fontsize=9, handlelength=1.4)
    right.set_title("Solving for the kernel gives the same answer")
    fig.tight_layout(w_pad=3)
    save(fig, "degradation.png")


def draw_results() -> None:
    """Validation error against network size, before and after the rework."""
    before = {row["name"]: row for row in read_json("course_validation.json")}
    after = {row["name"]: row for row in read_json("validation.json")}
    fig, ax = plt.subplots(figsize=(8.5, 4.6))

    for name in ("bicubic", "iterative back-projection"):
        mse = after[name]["mse"]
        ax.axhline(mse, color=MUTED, linewidth=1.2, dashes=(5, 3.3))
        ax.annotate(
            f"{name}, {mse:.0f}",
            (4.3e7, mse),
            (0, 7),
            textcoords="offset points",
            ha="right",
            color=MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )

    # name, label, label position relative to the point
    course = [
        ("srcnn_915", "SRCNN 9-1-5", (-9, 0), "right"),
        ("srcnn", "SRCNN 5-1-5", (-9, 0), "right"),
        ("espcn_tanh", "ESPCN, 3 layers", (9, 0), "left"),
        ("espcn", "ESPCN, 4 layers", (9, 0), "left"),
        ("rdn", "RDN, 6 blocks", (-9, 0), "right"),
        ("rdn_large", "RDN, 16 blocks", (0, 14), "center"),
    ]
    retrained = ["srcnn", "espcn", "rdn", "rdn + self-ensemble"]
    for name in ("srcnn", "espcn", "rdn"):
        x = after[name]["parameters"]
        ax.plot([x, x], [before[name]["mse"], after[name]["mse"]], color=GRAY, linewidth=1.2, zorder=1)
    for name, text, offset, align in course:
        row = before[name]
        dots(ax, row["parameters"], row["mse"], GRAY, label="course version" if name == "srcnn" else None)
        ax.annotate(
            text,
            (row["parameters"], row["mse"]),
            offset,
            textcoords="offset points",
            ha=align,
            va="center",
            fontsize=9,
        )
    for name in retrained:
        row = after[name]
        dots(ax, row["parameters"], row["mse"], BLUE, label="this repository" if name == "srcnn" else None)
    best = after["rdn + self-ensemble"]
    ax.annotate(
        f"with self-ensemble, {best['mse']:.0f}",
        (best["parameters"], best["mse"]),
        (-9, -3),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=9,
    )

    ax.set_xscale("log")
    ax.set_xlim(3e3, 4.5e7)
    ax.set_ylim(280, 630)
    ax.set_xticks([1e4, 1e5, 1e6, 1e7], ["10 K", "100 K", "1 M", "10 M"])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlabel("parameters (log scale)")
    ax.set_ylabel("validation MSE, lower is better")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    save(fig, "results.png")


def draw_comparison(data_dir: Path, ids: list[str], device: str) -> None:
    """The same validation images upscaled by every method."""
    pairs = load_split(data_dir, "validation")
    rows = [pairs.ids.index(i) for i in ids]
    lr, hr = pairs.lr[rows].to(device), pairs.hr[rows].to(device)
    networks = {
        name: load_model(ROOT / "weights" / f"{name}.pt", device) for name in ("srcnn", "espcn", "rdn")
    }
    columns = {
        "Input 32x32": lr,
        "Bicubic": super_resolve(bicubic, lr),
        "SRCNN": super_resolve(networks["srcnn"], lr),
        "ESPCN": super_resolve(networks["espcn"], lr),
        "RDN": super_resolve(self_ensemble(networks["rdn"]), lr),
        "Original 128x128": hr,
    }
    fig, axes = plt.subplots(
        len(ids), len(columns), figsize=(2 * len(columns), 2.18 * len(ids)), squeeze=False
    )
    for col, (title, images) in enumerate(columns.items()):
        scores = psnr(images, hr) if images.shape == hr.shape and images is not hr else None
        for row, ax in enumerate(axes[:, col]):
            ax.imshow(images[row].permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if scores is not None:
                ax.set_xlabel(f"{scores[row]:.2f} dB", fontsize=9, labelpad=3)
        axes[0, col].set_title(title, loc="center", pad=6)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    save(fig, "comparison.png")


def draw_larger_inputs(data_dir: Path, ids: list[str], device: str) -> None:
    """The RDN on 128x128 inputs, although it was trained on 32x32 ones. No ground truth exists."""
    pairs = load_split(data_dir, "validation")
    images = pairs.hr[[pairs.ids.index(i) for i in ids]].to(device)
    network = self_ensemble(load_model(ROOT / "weights" / "rdn.pt", device))
    rows = {"Bicubic": bicubic, "RDN": network}
    fig, axes = plt.subplots(2, len(ids), figsize=(3.6 * len(ids), 7.3), squeeze=False)
    for (title, upscaler), row in zip(rows.items(), axes, strict=True):
        for ax, image in zip(row, super_resolve(upscaler, images, batch_size=1), strict=True):
            ax.imshow(image.permute(1, 2, 0).cpu().numpy(), interpolation="lanczos")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        row[0].set_ylabel(title, fontsize=13, fontweight="bold", color=INK, labelpad=8)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.4)
    save(fig, "larger_inputs.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--images", nargs="+", default=["45", "567", "746", "786"], help="validation ids")
    parser.add_argument("--large-images", nargs="+", default=["45", "567", "603"], help="validation ids")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    draw_degradation()
    draw_results()
    draw_comparison(args.data_dir, args.images, args.device)
    draw_larger_inputs(args.data_dir, args.large_images, args.device)


if __name__ == "__main__":
    main()
