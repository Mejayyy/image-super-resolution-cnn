import csv

import pytest
import torch
import torch.nn.functional as F

from superres import training
from superres.config import TrainConfig
from superres.degradation import degrade
from superres.training import learning_rate_factor, reconstruction_loss, train

CONFIG = TrainConfig(
    model="espcn",
    model_args={"channels": [16, 8], "kernels": [3, 3, 3]},
    epochs=8,
    batch_size=8,
    learning_rate=3e-3,
    crop_size=64,
)


def test_training_lowers_the_error_and_writes_its_outputs(data_dir, tmp_path):
    metrics = train(CONFIG, data_dir, tmp_path / "run")
    with (tmp_path / "run" / "history.csv").open() as f:
        history = [float(row["val_mse"]) for row in csv.DictReader(f)]
    assert len(history) == CONFIG.epochs
    assert history[-1] < 0.5 * history[0]
    assert metrics["mse"] == pytest.approx(history[-1])
    assert (tmp_path / "run" / "model.pt").exists()


def test_resuming_gives_the_same_model_as_an_uninterrupted_run(data_dir, tmp_path, monkeypatch):
    train(CONFIG, data_dir, tmp_path / "full")

    save_state = training._save_state

    def save_then_stop(path, state):
        save_state(path, state)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(training, "_save_state", save_then_stop)
        with pytest.raises(KeyboardInterrupt):
            train(CONFIG, data_dir, tmp_path / "stopped")
    train(CONFIG, data_dir, tmp_path / "stopped", resume=True)

    full, stopped = (
        torch.load(tmp_path / run / "model.pt", weights_only=True) for run in ("full", "stopped")
    )
    for name, weight in full["state_dict"].items():
        assert torch.equal(weight, stopped["state_dict"][name]), name


def test_existing_runs_are_not_overwritten(data_dir, tmp_path):
    (tmp_path / "state.pt").touch()
    with pytest.raises(FileExistsError, match="--resume"):
        train(CONFIG, data_dir, tmp_path)


def test_consistency_weight_blends_the_two_errors():
    sr, hr, lr = torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16), torch.rand(1, 3, 4, 4)
    target, consistency = F.mse_loss(sr, hr), F.mse_loss(degrade(sr), lr)
    assert torch.equal(reconstruction_loss(sr, hr, lr), target)
    blended = reconstruction_loss(sr, hr, lr, consistency_weight=0.25)
    assert blended.item() == pytest.approx((0.75 * target + 0.25 * consistency).item())


def test_learning_rate_warms_up_then_decays():
    factors = [learning_rate_factor(s, total=1000, warmup=100, floor=0.01) for s in range(1001)]
    assert factors[0] == pytest.approx(0.01)
    assert max(factors) == factors[99] == pytest.approx(1)
    assert factors[100:] == sorted(factors[100:], reverse=True)
    assert factors[-1] == pytest.approx(0.01)


def test_config_files_and_overrides(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('model = "rdn"\nepochs = 5\n[model_args]\nblocks = 6\nlayers = 6\n')
    config = TrainConfig.from_toml(path, ["epochs=7", "learning_rate=1e-3", "model_args.blocks=2"])
    assert (config.epochs, config.learning_rate) == (7, 1e-3)
    assert config.model_args == {"blocks": 2, "layers": 6}
    with pytest.raises(ValueError, match="unknown settings"):
        TrainConfig.from_toml(path, ["epoch=7"])
