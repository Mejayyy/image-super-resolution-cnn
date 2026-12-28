import torch
from conftest import make_images

from superres.inference import bicubic, self_ensemble, super_resolve, super_resolve_tiled
from superres.models import build_model


def test_tiles_join_without_seams():
    torch.manual_seed(0)
    model = build_model("espcn", channels=(8, 8), kernels=(5, 3, 3)).eval()  # sees 4 pixels around
    lr = make_images(1, 80, seed=0)[..., :70]
    full = super_resolve(model, lr).int()

    def largest_difference(overlap):
        return (super_resolve_tiled(model, lr, tile=32, overlap=overlap).int() - full).abs().max()

    assert largest_difference(overlap=4) <= 1  # float rounding depends on the tile size
    assert largest_difference(overlap=0) > 5


def test_self_ensemble_averages_away_orientation_dependence():
    lr = torch.rand(1, 3, 8, 12)
    assert torch.allclose(self_ensemble(bicubic)(lr), bicubic(lr), atol=1e-5)

    model = self_ensemble(build_model("espcn", channels=(8, 8), kernels=(5, 3, 3)).eval())
    with torch.no_grad():
        assert torch.allclose(model(lr.flip(-1)), model(lr).flip(-1), atol=1e-5)
