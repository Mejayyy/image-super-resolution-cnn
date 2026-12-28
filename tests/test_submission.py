import pytest
import torch

from superres.submission import check_submission, write_submission


def test_pixels_are_written_row_by_row_as_rgb(tmp_path):
    image = torch.arange(12, dtype=torch.uint8).reshape(1, 2, 2, 3).permute(0, 3, 1, 2)
    write_submission(tmp_path / "s.csv", ["7"], image)
    header, row = (tmp_path / "s.csv").read_text().splitlines()
    assert header == "id," + ",".join(f"pixel_{i}" for i in range(12))
    assert row == "7," + ",".join(str(i) for i in range(12))
    check_submission(tmp_path / "s.csv", ["7"], values=12)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("id,pixel_1,pixel_0\n1,0,0\n", "header"),
        ("id,pixel_0,pixel_1\n1,0,256\n", "integers in 0..255"),
        ("id,pixel_0,pixel_1\n1,0\n", "integers in 0..255"),
        ("id,pixel_0,pixel_1\n2,0,0\n", "do not match"),
    ],
)
def test_malformed_files_are_rejected(tmp_path, content, message):
    (tmp_path / "s.csv").write_text(content)
    with pytest.raises(ValueError, match=message):
        check_submission(tmp_path / "s.csv", ["1"], values=2)
