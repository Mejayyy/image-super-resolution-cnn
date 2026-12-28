import numpy as np
import pytest
import torch
from conftest import make_images
from PIL import Image

from superres.degradation import (
    back_project,
    bicubic_kernel,
    compare_candidates,
    consistency_error,
    degrade,
    estimate_kernel,
)
from superres.inference import bicubic
from superres.metrics import to_uint8


def test_degrade_matches_pillow_bicubic():
    hr = make_images(4, 128, seed=0)
    ours = to_uint8(degrade(hr.float() / 255)).permute(0, 2, 3, 1).numpy().astype(int)
    pillow = [
        np.asarray(Image.fromarray(im).resize((32, 32), Image.Resampling.BICUBIC))
        for im in hr.permute(0, 2, 3, 1).numpy()
    ]
    assert np.abs(ours - np.stack(pillow)).max() <= 1


def test_degrade_rejects_sizes_that_do_not_divide():
    with pytest.raises(ValueError, match="multiple of 4"):
        degrade(torch.rand(1, 3, 30, 32))


def test_the_true_operator_is_identified():
    hr = make_images(8, 128, seed=1)
    lr = to_uint8(degrade(hr.float() / 255))
    best, second = compare_candidates(lr, hr)[:2]
    assert best["operator"] == "bicubic, anti-aliased"
    assert best["exact_pixels"] > 0.99
    assert second["mse"] > 10 * best["mse"]


def test_least_squares_recovers_the_bicubic_kernel():
    hr = make_images(40, 128, seed=2)
    kernel = estimate_kernel(to_uint8(degrade(hr.float() / 255)), hr)
    keys = bicubic_kernel()
    assert kernel.sum().item() == pytest.approx(1, abs=1e-3)
    assert (kernel - torch.outer(keys, keys)).norm() / keys.square().sum() < 0.1


def test_consistency_error_is_zero_only_for_images_that_match_the_input():
    hr = make_images(3, 128, seed=4)
    lr = to_uint8(degrade(hr.float() / 255))
    assert consistency_error(hr, lr, batch_size=2) < 0.01
    assert consistency_error(hr.flip(-1), lr) > 10


def test_back_projection_restores_consistency_and_lowers_the_error():
    hr = make_images(4, 128, seed=3).float() / 255
    lr = degrade(hr)
    start = bicubic(lr)
    projected = back_project(start, lr, iterations=30)

    def error(a, b):
        return (a - b).square().mean().item()

    assert error(degrade(projected), lr) < 0.01 * error(degrade(start), lr)
    assert error(projected, hr) < error(start, hr)
