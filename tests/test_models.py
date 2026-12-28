import pytest
import torch

from superres.models import build_model, count_macs, count_parameters, load_model, save_model

PAPER_SRCNN = {"channels": (64, 32), "kernels": (9, 1, 5)}
PAPER_ESPCN = {"channels": (64, 32), "kernels": (5, 3, 3), "activation": "tanh"}


@pytest.mark.parametrize(
    ("name", "args", "parameters"),
    [
        ("srcnn", {}, 16_259),
        ("srcnn", PAPER_SRCNN, 20_099),
        ("espcn", {}, 256_144),
        ("espcn", PAPER_ESPCN, 37_200),
        ("rdn", {}, 5_512_451),
        ("rdn", {"blocks": 16, "layers": 8}, 22_566_531),
    ],
)
def test_parameter_counts(name, args, parameters):
    assert count_parameters(build_model(name, **args)) == parameters


@pytest.mark.parametrize("name", ["srcnn", "espcn", "rdn"])
def test_upscales_any_input_size_by_four(name):
    args = {"growth": 8, "blocks": 2, "layers": 2} if name == "rdn" else {}
    assert build_model(name, **args)(torch.rand(2, 3, 12, 20)).shape == (2, 3, 48, 80)


def test_mac_counts():
    # SRCNN filters the upscaled 128x128 image, ESPCN the 32x32 input
    assert count_macs(build_model("srcnn")) == (3 * 128 * 25 + 128 * 32 + 32 * 3 * 25) * 128**2
    weights = 3 * 128 * 49 + 128 * 64 * 25 + 64 * 32 * 9 + 32 * 48 * 9
    assert count_macs(build_model("espcn")) == weights * 32**2


def test_every_rdn_parameter_receives_a_gradient():
    model = build_model("rdn", features=8, growth=8, blocks=2, layers=2)
    model(torch.rand(1, 3, 8, 8)).square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_saved_model_can_be_rebuilt_from_its_file_alone(tmp_path):
    args = {"channels": [8, 4], "kernels": [3, 1, 3], "activation": "tanh"}
    model = build_model("srcnn", **args)
    save_model(tmp_path / "model.pt", model, "srcnn", args, {"mse": 1.0})
    x = torch.rand(1, 3, 8, 8)
    assert torch.equal(load_model(tmp_path / "model.pt")(x), model(x))


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        build_model("vgg")
