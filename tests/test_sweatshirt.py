"""Long-sleeved closed tops: the folder name, the photo orientation and how they are worn."""

import json

import cv2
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


def _flat_sweatshirt():
    """A drawn long-sleeved top with both sleeves spread: picture and outline."""
    mask = np.zeros((700, 1100), np.uint8)
    cv2.rectangle(mask, (380, 120), (720, 620), 255, -1)
    cv2.fillPoly(mask, [np.array([[390, 120], [380, 260], [70, 470], [30, 390]])], 255)
    cv2.fillPoly(mask, [np.array([[710, 120], [720, 260], [1030, 470], [1070, 390]])], 255)
    rgb = np.full((700, 1100, 3), 230, np.uint8)
    rgb[mask > 0] = (140, 180, 190)
    return rgb, mask


def test_the_front_photo_gives_the_logo_and_the_back_photo_gives_the_shape():
    back, mask_b = _flat_sweatshirt()
    front, mask_f = _flat_sweatshirt()
    front[290:330, 500:600] = (20, 20, 20)  # the logo
    out, mask, warnings = pipeline.sweatshirt_front(front, mask_f, back, mask_b)
    assert warnings == []
    assert (mask == mask_b[:, ::-1]).all()
    assert out[310, 550].mean() < 80 and out[500, 550].mean() > 140


def test_an_unreadable_front_photo_gives_a_plain_front_instead_of_no_garment():
    back, mask_b = _flat_sweatshirt()
    blob = np.zeros_like(mask_b)
    blob[100:600, 300:800] = 255  # no sleeves to find
    for mask_f in (None, blob):
        out, mask, warnings = pipeline.sweatshirt_front(np.full_like(back, 60), mask_f, back, mask_b)
        assert (out == back[:, ::-1]).all() and (mask == mask_b[:, ::-1]).all()
        assert len(warnings) == 1 and "plain" in warnings[0]
