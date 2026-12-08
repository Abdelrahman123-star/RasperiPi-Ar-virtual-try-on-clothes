"""Photo outfits for the G key (data/wardrobe/outfits.json) and building every input folder (--all)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from fixtures.synthetic_jeans import render_pair
from tryon.app import main as app_main
from tryon.garments.halo_outfits import load_halo_outfits
from tryon.reconstruct.pipeline import ReconstructionError, category_from_name, reconstruct_all


def _fake_item(wardrobe: Path, name: str, category: str, status: str = "valid") -> None:
    """Only what outfit discovery reads: garment.glb exists + metadata.json category/status."""
    d = wardrobe / name
    d.mkdir(parents=True)
    (d / "garment.glb").write_bytes(b"")
    (d / "metadata.json").write_text(json.dumps({"category": category, "status": status}), encoding="utf-8")


@pytest.fixture
def wardrobe(tmp_path: Path) -> Path:
    w = tmp_path / "wardrobe"
    _fake_item(w, "tshirt_001", "tshirt")
    _fake_item(w, "tshirt_002", "tshirt")
    _fake_item(w, "jeans_001", "jeans")
    _fake_item(w, "jeans_bad", "jeans", status="invalid")
    _fake_item(w, "dress_011", "dress")
    return w


def _write_outfits(w: Path, data: object) -> None:
    (w / "outfits.json").write_text(json.dumps(data), encoding="utf-8")


def test_outfits_file_in_order_and_unwearable_items_skipped(wardrobe: Path) -> None:
    _write_outfits(
        wardrobe,
        [
            {"name": "casual", "items": ["tshirt_001", "jeans_001"]},
            {"name": "evening", "items": ["dress_011"]},  # unsupported type -> whole outfit dropped
            {"name": "half", "items": ["tshirt_002", "missing_item", "jeans_bad"]},
        ],
    )
    outfits = load_halo_outfits(wardrobe)
    assert [o.name for o in outfits] == ["casual", "half"]
    assert [p.name for p in outfits[0].items] == ["tshirt_001", "jeans_001"]
    assert [p.name for p in outfits[1].items] == ["tshirt_002"]


def test_two_tops_in_one_outfit_keeps_the_last(wardrobe: Path) -> None:
    _write_outfits(wardrobe, [{"items": ["tshirt_001", "jeans_001", "tshirt_002"]}])
    (o,) = load_halo_outfits(wardrobe)
    assert o.name == "outfit 1"
    assert [p.name for p in o.items] == ["jeans_001", "tshirt_002"]


def test_without_file_every_wearable_item_is_an_outfit(wardrobe: Path) -> None:
    outfits = load_halo_outfits(wardrobe)
    assert [o.name for o in outfits] == ["jeans_001", "tshirt_001", "tshirt_002"]


@pytest.mark.parametrize("data", ["not json", {"name": "x"}, [{"name": "x", "items": "tshirt_001"}]])
def test_malformed_outfits_file_is_an_error(wardrobe: Path, data: object) -> None:
    if data == "not json":
        (wardrobe / "outfits.json").write_text("[{", encoding="utf-8")
    else:
        _write_outfits(wardrobe, data)
    with pytest.raises(ValueError, match="outfits.json"):
        load_halo_outfits(wardrobe)


def test_named_outfits_file_must_exist(wardrobe: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        load_halo_outfits(wardrobe, wardrobe / "nope.json")


def test_outfits_flag_needs_gl_and_excludes_halo_garment(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        app_main(["--mode", "cv2", "--outfits"])
    with pytest.raises(SystemExit):
        app_main(["--outfits", "--halo-garment", str(tmp_path)])
    with pytest.raises(SystemExit):
        app_main(["--outfits", str(tmp_path / "missing.json")])


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("tshirt_001", "tshirt"),
        ("Tee_blue", "tshirt"),
        ("jeans_001", "jeans"),
        ("Trousers-2", "jeans"),
        ("item_7", None),
    ],
)
def test_category_from_folder_name(name: str, expected: str | None) -> None:
    assert category_from_name(name) == expected


@pytest.mark.parametrize("name", ["dress_011", "jacket_001", "Shirt_3", "hoodie"])
def test_unsupported_folder_names_are_reported(name: str) -> None:
    with pytest.raises(ReconstructionError, match="not supported yet"):
        category_from_name(name)


def test_build_all_builds_good_folders_and_skips_bad_ones(tmp_path: Path) -> None:
    inputs, out = tmp_path / "test_inputs", tmp_path / "wardrobe"
    front, back = render_pair()
    good = inputs / "jeans_042"
    good.mkdir(parents=True)
    Image.fromarray(front).save(good / "front.png")
    Image.fromarray(back).save(good / "back.png")
    (inputs / "empty_item").mkdir()  # no photos
    (inputs / "dress_011").mkdir()  # unsupported type (photos not even needed)

    entries = {e.name: e for e in reconstruct_all(inputs, out_root=out, preview=False)}
    assert set(entries) == {"jeans_042", "empty_item", "dress_011"}
    assert entries["jeans_042"].result is not None
    assert entries["jeans_042"].result.status == "valid"
    assert (out / "jeans_042" / "garment.glb").is_file()
    assert entries["empty_item"].result is None and "no 'front" in entries["empty_item"].message
    assert entries["dress_011"].result is None and "not supported" in entries["dress_011"].message

    again = {e.name: e for e in reconstruct_all(inputs, out_root=out, preview=False)}
    assert again["jeans_042"].result is not None and again["jeans_042"].result.cached
    # the built item is directly wearable as an outfit
    assert [o.name for o in load_halo_outfits(out)] == ["jeans_042"]


def test_unbuilt_jacket_says_not_supported(wardrobe: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write_outfits(wardrobe, [{"name": "jacket look", "items": ["jacket_001", "jeans_001"]}])
    (o,) = load_halo_outfits(wardrobe)
    assert [p.name for p in o.items] == ["jeans_001"]
    assert "'jacket' is not supported yet" in caplog.text
