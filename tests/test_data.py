import pytest
import torch

from superres.data import dihedral, load_split, training_batches, undo_dihedral
from superres.degradation import degrade


def test_load_split(data_dir):
    pairs = load_split(data_dir, "train")
    assert pairs.lr.shape == (24, 3, 32, 32)
    assert pairs.hr.shape == (24, 3, 128, 128)
    assert pairs.lr.dtype == torch.uint8
    assert pairs.ids[:2] == ["1", "2"]
    assert len(load_split(data_dir, "train", limit=5)) == 5


def test_test_split_has_no_targets(data_dir):
    assert load_split(data_dir, "test").hr is None


def test_missing_data_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        load_split(tmp_path, "train")


def test_dihedral_transforms_are_distinct_and_reversible():
    x = torch.rand(1, 3, 6, 9)
    square = torch.rand(1, 3, 6, 6)
    assert all(torch.equal(undo_dihedral(dihedral(x, k), k), x) for k in range(8))
    variants = [dihedral(square, k) for k in range(8)]
    assert all(not torch.equal(variants[i], variants[j]) for i in range(8) for j in range(i))


@pytest.mark.parametrize(("redegrade_prob", "lr_size"), [(0.0, 32), (1.0, 24)])
def test_augmented_inputs_still_match_their_targets(data_dir, redegrade_prob, lr_size):
    pairs = load_split(data_dir, "train")
    generator = torch.Generator().manual_seed(0)
    batches = list(training_batches(pairs, 5, generator, redegrade_prob=redegrade_prob, crop_size=96))
    assert len(batches) == 4  # 24 images, the incomplete batch is dropped
    for lr, hr in batches:
        assert lr.shape == (5, 3, lr_size, lr_size)
        assert hr.shape == (5, 3, 4 * lr_size, 4 * lr_size)
        assert (degrade(hr) - lr).abs().max() < 1.5 / 255


def test_epoch_visits_every_image_once(data_dir):
    pairs = load_split(data_dir, "train")
    batches = training_batches(pairs, 6, torch.Generator().manual_seed(1), dihedral_aug=False)
    seen = torch.cat([hr for _, hr in batches]).mul(255).round().to(torch.uint8)
    assert {im.numpy().tobytes() for im in seen} == {im.numpy().tobytes() for im in pairs.hr}
