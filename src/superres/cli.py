"""Command line: analyze, train, evaluate, predict and submit."""

from __future__ import annotations

import argparse
import glob
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image

from .config import TrainConfig
from .data import load_split, read_image
from .degradation import bicubic_kernel, compare_candidates, consistency_error, estimate_kernel
from .inference import (
    bicubic,
    iterative_back_projection,
    self_ensemble,
    super_resolve,
    super_resolve_tiled,
)
from .metrics import score_images
from .models import count_macs, count_parameters, load_model
from .submission import check_submission, write_submission
from .training import train

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _save_json(path: Path | None, data: object) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Saved {path}")


def _expand(paths: Sequence[Path]) -> list[Path]:
    """Resolve wildcards, which PowerShell and cmd pass on instead of expanding them."""
    return [Path(match) for path in paths for match in sorted(glob.glob(str(path))) or [str(path)]]


def cmd_analyze(args: argparse.Namespace) -> None:
    pairs = load_split(args.data_dir, "train", args.limit)
    results = compare_candidates(pairs.lr, pairs.hr)
    print(f"{'downscaling operator':28s}{'MSE':>10s}{'exact pixels':>14s}")
    for r in results:
        print(f"{r['operator']:28s}{r['mse']:10.3f}{r['exact_pixels']:14.1%}")
    kernel = estimate_kernel(pairs.lr, pairs.hr)
    keys = bicubic_kernel(kernel.shape[0])
    theory = torch.outer(keys, keys)
    difference = ((kernel - theory).norm() / theory.norm()).item()
    print(f"\nLeast-squares kernel vs. bicubic (a = -0.5): {difference:.1%} relative difference")
    _save_json(
        args.output,
        {
            "images": len(pairs),
            "candidates": results,
            "kernel_relative_difference": difference,
            "estimated_kernel_1d": kernel.sum(0).tolist(),
            "bicubic_kernel_1d": keys.tolist(),
        },
    )


def cmd_train(args: argparse.Namespace) -> None:
    config = TrainConfig.from_toml(args.config, args.set)
    run_dir = args.output or Path("runs") / args.config.stem
    metrics = train(config, args.data_dir, run_dir, device=args.device, limit=args.limit, resume=args.resume)
    print(f"Saved {run_dir / 'model.pt'}:", "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))


def cmd_evaluate(args: argparse.Namespace) -> None:
    pairs = load_split(args.data_dir, "validation", args.limit).to(args.device)
    rows = []

    def add(name: str, images: torch.Tensor, parameters: int = 0, macs: int = 0) -> None:
        scores = score_images(images, pairs.hr)
        consistency = consistency_error(images, pairs.lr)
        rows.append(
            {"name": name, "parameters": parameters, "macs": macs, **scores, "consistency_mse": consistency}
        )
        print(
            f"{name:28s}{parameters:>12,}{macs / 1e9:8.2f}{scores['mse']:9.2f}{scores['psnr']:8.3f}"
            f"{scores['ssim']:8.4f}{consistency:13.2f}",
            flush=True,
        )

    print(f"{'':28s}{'parameters':>12s}{'GMACs':>8s}{'MSE':>9s}{'PSNR':>8s}{'SSIM':>8s}{'consistency':>13s}")
    add("bicubic", super_resolve(bicubic, pairs.lr))
    add("iterative back-projection", super_resolve(iterative_back_projection, pairs.lr))
    for path in _expand(args.weights):
        model = load_model(path, args.device)
        parameters, macs = count_parameters(model), count_macs(model)
        add(path.stem, super_resolve(model, pairs.lr), parameters, macs)
        if args.self_ensemble:
            images = super_resolve(self_ensemble(model), pairs.lr)
            add(f"{path.stem} + self-ensemble", images, parameters, 8 * macs)
    _save_json(args.output, rows)


def cmd_predict(args: argparse.Namespace) -> None:
    paths = []
    for path in _expand(args.inputs):
        if path.is_dir():
            paths += sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        else:
            paths.append(path)
    model = load_model(args.weights, args.device)
    if args.self_ensemble:
        model = self_ensemble(model)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in paths:
        image = torch.tensor(read_image(path)).permute(2, 0, 1).unsqueeze(0).to(args.device)
        sr = super_resolve_tiled(model, image)[0].permute(1, 2, 0).cpu().numpy()
        target = args.output / f"{path.stem}_x4.png"
        Image.fromarray(sr).save(target)
        print(f"{path} -> {target} ({sr.shape[1]}x{sr.shape[0]})")


def cmd_submit(args: argparse.Namespace) -> None:
    pairs = load_split(args.data_dir, "test").to(args.device)
    model = load_model(args.weights, args.device)
    if args.self_ensemble:
        model = self_ensemble(model)
    images = super_resolve(model, pairs.lr)
    write_submission(args.output, pairs.ids, images)
    check_submission(args.output, pairs.ids, values=images[0].numel())
    print(f"Wrote and checked {args.output} ({len(pairs)} images)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="superres", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def command(name: str, handler, help_text: str, *, data: bool = True) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text, description=help_text)
        sub.set_defaults(handler=handler)
        if data:
            sub.add_argument("--data-dir", type=Path, default=Path("data"), help="competition files")
        sub.add_argument("--device", default=device)
        return sub

    sub = command("analyze", cmd_analyze, "Find out how the low-resolution images were made.")
    sub.add_argument("--limit", type=int, default=500, help="training pairs to use")
    sub.add_argument("--output", type=Path, help="save the results as JSON")

    sub = command("train", cmd_train, "Train a network from a config file.")
    sub.add_argument("--config", type=Path, required=True)
    sub.add_argument("--output", type=Path, help="run folder (default: runs/<config name>)")
    sub.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="override config settings")
    sub.add_argument("--limit", type=int, help="use only the first images of each split")
    sub.add_argument("--resume", action="store_true", help="continue an interrupted run")

    sub = command("evaluate", cmd_evaluate, "Score trained weights and baselines on the validation set.")
    sub.add_argument("--weights", type=Path, nargs="*", default=[])
    sub.add_argument("--self-ensemble", action="store_true", help="also score 8x self-ensembling")
    sub.add_argument("--limit", type=int, help="use only the first images")
    sub.add_argument("--output", type=Path, help="save the results as JSON")

    sub = command("predict", cmd_predict, "Upscale your own images 4x.", data=False)
    sub.add_argument("inputs", type=Path, nargs="+", help="image files or folders")
    sub.add_argument("--weights", type=Path, required=True)
    sub.add_argument("--output", type=Path, default=Path("upscaled"))
    sub.add_argument("--self-ensemble", action="store_true")

    sub = command("submit", cmd_submit, "Write the Kaggle submission file.")
    sub.add_argument("--weights", type=Path, required=True)
    sub.add_argument("--output", type=Path, default=Path("submission.csv"))
    sub.add_argument("--self-ensemble", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.handler(args)
    return 0
