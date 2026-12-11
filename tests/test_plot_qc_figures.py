import numpy as np
from PIL import Image

from ipfx.plot_qc_figures import plot_images, safe_mkdir


def test_safe_mkdir_creates_directories(tmp_path):
    directory = tmp_path / "a" / "b"

    assert safe_mkdir(str(directory)) is not None
    assert directory.is_dir()


def test_safe_mkdir_existing_directory(tmp_path):
    assert safe_mkdir(str(tmp_path)) is None
    assert tmp_path.is_dir()


def test_plot_images(tmp_path):
    data = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    Image.fromarray(data).save(tmp_path / "image.tif")
    sizes = {"small": 16, "large": None}
    image_sets = {}

    plot_images(str(tmp_path), sizes, image_sets)

    assert image_sets == {
        "images": {
            "small": [str(tmp_path / "image_0_small.jpg")],
            "large": [str(tmp_path / "image_0_large.jpg")],
        }
    }
    with Image.open(tmp_path / "image_0_small.jpg") as small:
        assert small.size == (16, 16)
    with Image.open(tmp_path / "image_0_large.jpg") as large:
        assert large.size == (64, 64)
