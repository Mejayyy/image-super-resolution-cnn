import math

import pytest
import torch
from conftest import make_images

from superres.metrics import mse, psnr, score_images, ssim, to_uint8


def test_identical_images():
    images = make_images(2, 64, seed=0)
    assert mse(images, images).tolist() == [0, 0]
    assert psnr(images, images).tolist() == [math.inf, math.inf]
    assert ssim(images, images).tolist() == pytest.approx([1, 1])


def test_constant_offset_has_a_known_error():
    a = torch.full((1, 3, 32, 32), 100, dtype=torch.uint8)
    assert mse(a, a + 10).item() == 100
    assert psnr(a, a + 10).item() == pytest.approx(10 * math.log10(255**2 / 100))


def test_ssim_matches_scikit_image():
    # structural_similarity(x, y, channel_axis=0, gaussian_weights=True, sigma=1.5,
    #                       use_sample_covariance=False, data_range=255), scikit-image 0.26
    ramp = torch.arange(48 * 40, dtype=torch.float32).reshape(48, 40)
    x = torch.stack([(ramp * k) % 256 for k in (1, 3, 7)]).unsqueeze(0).to(torch.uint8)
    y = torch.stack([(ramp * k * 0.9 + 12) % 256 for k in (1, 3, 7)]).unsqueeze(0).to(torch.uint8)
    assert ssim(x, y).item() == pytest.approx(-0.059586, abs=1e-4)


def test_scores_average_over_images_not_pixels():
    hr = torch.full((2, 3, 32, 32), 100, dtype=torch.uint8)
    sr = hr.clone()
    sr[0] += 1
    sr[1] += 100
    expected = (10 * math.log10(255**2 / 1) + 10 * math.log10(255**2 / 100**2)) / 2
    assert score_images(sr, hr)["psnr"] == pytest.approx(expected, rel=1e-5)


def test_to_uint8_clamps_and_rounds():
    assert to_uint8(torch.tensor([-0.2, 0.0, 0.5, 1.7])).tolist() == [0, 0, 128, 255]


def test_float_images_are_rejected():
    with pytest.raises(TypeError, match="uint8"):
        score_images(torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16))
