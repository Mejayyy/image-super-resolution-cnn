import json

from PIL import Image

from superres.cli import main

CONFIG = """
model = "espcn"
epochs = 2
batch_size = 8
crop_size = 64
[model_args]
channels = [8, 8]
kernels = [3, 3, 3]
"""


def test_full_workflow(data_dir, tmp_path, capsys):
    data = ["--data-dir", str(data_dir), "--device", "cpu"]
    (tmp_path / "config.toml").write_text(CONFIG)
    run, weights = tmp_path / "run", str(tmp_path / "run" / "model.pt")

    main(["analyze", *data, "--output", str(tmp_path / "analysis.json")])
    analysis = json.loads((tmp_path / "analysis.json").read_text())
    assert analysis["candidates"][0]["operator"] == "bicubic, anti-aliased"

    main(["train", *data, "--config", str(tmp_path / "config.toml"), "--output", str(run)])
    main(
        [
            "evaluate",
            *data,
            "--weights",
            str(run / "*del.pt"),
            "--self-ensemble",
            "--output",
            str(tmp_path / "e.json"),
        ]
    )
    names = [row["name"] for row in json.loads((tmp_path / "e.json").read_text())]
    assert names == ["bicubic", "iterative back-projection", "model", "model + self-ensemble"]

    main(["submit", *data, "--weights", weights, "--output", str(tmp_path / "submission.csv")])
    assert "Wrote and checked" in capsys.readouterr().out

    image = data_dir / "test_input" / "input_image00001.png"
    main(["predict", str(image), "--weights", weights, "--device", "cpu", "--output", str(tmp_path)])
    assert Image.open(tmp_path / "input_image00001_x4.png").size == (128, 128)
