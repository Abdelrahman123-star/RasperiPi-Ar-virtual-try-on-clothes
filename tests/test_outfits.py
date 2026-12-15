"""Photo outfits for the G key (data/wardrobe/outfits.json) and building every input folder (--all)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

from fixtures.synthetic_jeans import render_pair
from tryon.app import main as app_main
from tryon.garments import halo_outfits, input_watcher
from tryon.garments.halo_outfits import load_halo_outfits, scan_halo_wardrobe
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
    _fake_item(w, "coat_9", "coat")  # no template for coats
    return w


def _write_outfits(w: Path, data: object) -> None:
    (w / "outfits.json").write_text(json.dumps(data), encoding="utf-8")


def test_outfits_file_in_order_and_unwearable_items_skipped(wardrobe: Path) -> None:
    _write_outfits(
        wardrobe,
        [
            {"name": "casual", "items": ["tshirt_001", "jeans_001"]},
            {"name": "evening", "items": ["coat_9"]},  # unsupported type -> whole outfit dropped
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


def test_without_file_tops_are_worn_on_the_bottom(wardrobe: Path) -> None:
    outfits = load_halo_outfits(wardrobe)
    assert [o.name for o in outfits] == ["tshirt_001 + jeans_001", "tshirt_002 + jeans_001"]
    assert [p.name for p in outfits[0].items] == ["tshirt_001", "jeans_001"]


@pytest.fixture
def dress_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rules for dresses/jackets are ready before their templates; pretend they are built."""
    monkeypatch.setattr(halo_outfits, "SUPPORTED_CATEGORIES", ("tshirt", "jeans", "jacket", "dress"))


def test_auto_rules_dress_alone_jacket_on_jeans_key2_bottom(tmp_path: Path, dress_supported: None) -> None:
    w = tmp_path / "wardrobe"
    _fake_item(w, "a_tshirt", "tshirt")
    _fake_item(w, "b_jacket", "jacket")
    _fake_item(w, "c_dress", "dress")
    _fake_item(w, "jeans_1", "jeans")
    _fake_item(w, "jeans_2", "jeans")
    wr = scan_halo_wardrobe(w)
    first = [[p.name for p in o.items] for o in wr.outfits(0)]
    assert first == [["a_tshirt", "jeans_1"], ["b_jacket", "jeans_1"], ["c_dress"]]
    second = [[p.name for p in o.items] for o in wr.outfits(1)]  # key 2: next bottom under the tops
    assert second == [["a_tshirt", "jeans_2"], ["b_jacket", "jeans_2"], ["c_dress"]]
    assert wr.item_names == {"a_tshirt", "b_jacket", "c_dress", "jeans_1", "jeans_2"}


def test_only_bottoms_are_shown_alone(tmp_path: Path) -> None:
    w = tmp_path / "wardrobe"
    _fake_item(w, "jeans_1", "jeans")
    assert [o.name for o in load_halo_outfits(w)] == ["jeans_1"]


def test_dress_in_hand_made_outfit_replaces_top_and_bottom(tmp_path: Path, dress_supported: None) -> None:
    w = tmp_path / "wardrobe"
    _fake_item(w, "tshirt_1", "tshirt")
    _fake_item(w, "jeans_1", "jeans")
    _fake_item(w, "dress_1", "dress")
    _write_outfits(w, [{"name": "x", "items": ["tshirt_1", "jeans_1", "dress_1"]}])
    (o,) = load_halo_outfits(w)
    assert [p.name for p in o.items] == ["dress_1"]


def test_watcher_builds_after_photos_stop_changing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs, w = tmp_path / "inputs", tmp_path / "wardrobe"
    (inputs / "tshirt_9").mkdir(parents=True)
    calls: list[list[str]] = []

    def fake_command(d: Path) -> list[str]:  # a real (tiny) child process instead of a full build
        calls.append([str(d)])
        return [sys.executable, "-c", "pass"]

    monkeypatch.setattr(input_watcher, "build_command", fake_command)
    watcher = input_watcher.WardrobeInputWatcher(inputs, w, interval_s=0.05)
    assert watcher.needs_build()  # never built
    watcher.build_now()
    assert not watcher.needs_build() and (w / input_watcher.SIGNATURE_FILENAME).is_file()
    assert not watcher.poll_finished()  # startup build is not reported as "new"
    # a fresh watcher (next app start) remembers the last build: no rebuild without changes
    assert not input_watcher.WardrobeInputWatcher(inputs, w).needs_build()

    watcher.start()
    try:
        (inputs / "tshirt_9" / "front.png").write_bytes(b"x")
        deadline = time.monotonic() + 10.0
        while not watcher.poll_finished():
            assert time.monotonic() < deadline, "background build never finished"
            time.sleep(0.02)
    finally:
        watcher.stop()
    assert len(calls) == 2 and not watcher.needs_build()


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
        ("jacket_001", "jacket"),
        ("Dress_011", "dress"),
    ],
)
def test_category_from_folder_name(name: str, expected: str | None) -> None:
    assert category_from_name(name) == expected


@pytest.mark.parametrize("name", ["coat_011", "skirt_001", "Shirt_3", "hoodie"])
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
    (inputs / "skirt_011").mkdir()  # unsupported type (photos not even needed)

    entries = {e.name: e for e in reconstruct_all(inputs, out_root=out, preview=False)}
    assert set(entries) == {"jeans_042", "empty_item", "skirt_011"}
    assert entries["jeans_042"].result is not None
    assert entries["jeans_042"].result.status == "valid"
    assert (out / "jeans_042" / "garment.glb").is_file()
    assert entries["empty_item"].result is None and "no 'front" in entries["empty_item"].message
    assert entries["skirt_011"].result is None and "not supported" in entries["skirt_011"].message

    again = {e.name: e for e in reconstruct_all(inputs, out_root=out, preview=False)}
    assert again["jeans_042"].result is not None and again["jeans_042"].result.cached
    # the built item is directly wearable as an outfit
    assert [o.name for o in load_halo_outfits(out)] == ["jeans_042"]


def test_unbuilt_coat_says_not_supported(wardrobe: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write_outfits(wardrobe, [{"name": "coat look", "items": ["coat_001", "jeans_001"]}])
    (o,) = load_halo_outfits(wardrobe)
    assert [p.name for p in o.items] == ["jeans_001"]
    assert "'coat' is not supported yet" in caplog.text
