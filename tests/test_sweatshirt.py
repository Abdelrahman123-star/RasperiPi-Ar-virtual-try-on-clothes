"""Long-sleeved closed tops: the folder name, the photo orientation and how they are worn."""

import json

import numpy as np
import pytest

from tryon.garments.halo_outfits import scan_halo_wardrobe
from tryon.reconstruct import pipeline


@pytest.mark.parametrize("name", ["sweatshirt_001", "Sweater_blue", "longsleeve_2"])
def test_folder_names(name):
    assert pipeline.category_from_name(name) == "sweatshirt"


def test_a_hoodie_is_still_reported_as_unsupported():
    with pytest.raises(pipeline.ReconstructionError):
        pipeline.category_from_name("hoodie_001")


@pytest.mark.parametrize(("readable", "expected"), [({0, 1, 2, 3}, 0), ({1, 2}, 1), ({2}, 2), (set(), 0)])
def test_a_photo_is_turned_only_if_it_cannot_be_read_as_taken(monkeypatch, readable, expected):
    mask = np.zeros((40, 60), np.uint8)
    mask[0, 0] = 1
    turned = {k: np.rot90(mask, k) for k in range(4)}

    def fake_landmarks(m, gray):
        k = next(k for k, t in turned.items() if t.shape == m.shape and (t == m).all())
        if k not in readable:
            raise ValueError("armpit not found")

    monkeypatch.setattr(pipeline, "detect_tee_landmarks", fake_landmarks)
    assert pipeline.sweatshirt_upright_rotation(mask) == expected


def test_a_sweatshirt_is_a_top_worn_on_the_jeans(tmp_path):
    for name, category in (("sweatshirt_001", "sweatshirt"), ("jeans_001", "jeans")):
        item = tmp_path / name
        item.mkdir()
        (item / "garment.glb").write_bytes(b"x")
        (item / "metadata.json").write_text(json.dumps({"category": category, "status": "valid"}))
    outfits = scan_halo_wardrobe(tmp_path).outfits()
    assert [o.name for o in outfits] == ["sweatshirt_001 + jeans_001"]
