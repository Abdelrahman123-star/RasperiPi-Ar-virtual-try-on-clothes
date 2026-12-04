from pathlib import Path

import pytest

from tryon.config import _deep_merge, load_config


def test_deep_merge_nested():
    base = {"a": {"x": 1, "y": 2}, "b": 1}
    out = _deep_merge(base, {"a": {"y": 3}, "c": 4})
    assert out == {"a": {"x": 1, "y": 3}, "b": 1, "c": 4}
    assert base["a"]["y"] == 2  # base untouched


def test_profile_overrides_default(tmp_path: Path):
    (tmp_path / "default.yaml").write_text("camera:\n  width: 640\n  height: 480\n")
    (tmp_path / "pi.yaml").write_text("camera:\n  width: 320\n")
    cfg = load_config("pi", config_dir=tmp_path)
    assert cfg["camera"] == {"width": 320, "height": 480}


def test_unknown_profile_fails(tmp_path: Path):
    (tmp_path / "default.yaml").write_text("a: 1\n")
    with pytest.raises(FileNotFoundError):
        load_config("nope", config_dir=tmp_path)


def test_repo_default_config_loads():
    cfg = load_config("default")
    assert cfg["camera"]["mirror"] is True
    assert cfg["pose"]["inference_width"] > 0
