from ipfx.plot_qc_figures import safe_mkdir


def test_safe_mkdir_creates_directories(tmp_path):
    directory = tmp_path / "a" / "b"

    assert safe_mkdir(str(directory)) is not None
    assert directory.is_dir()


def test_safe_mkdir_existing_directory(tmp_path):
    assert safe_mkdir(str(tmp_path)) is None
    assert tmp_path.is_dir()
