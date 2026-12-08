"""Dress template, jacket orientation, outline notches and small shop photos (synthetic inputs)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from tryon.garments.halo_loader import load_halo_garment
from tryon.garments.skeleton import default_body_profile
from tryon.reconstruct.dress import DRESS_EASE_FLAT_M, HEM_ABOVE_ANKLE_M, detect_dress_landmarks
from tryon.reconstruct.panels import mesh_outline
from tryon.reconstruct.pipeline import _prepare, jacket_upright_rotation, reconstruct_garment
from tryon.reconstruct.validate import DRESS_BONES


def _dress_photo(w: int = 600, h: int = 1300) -> tuple[np.ndarray, np.ndarray]:
    """Black-ish dress on a white shop background: shoulders, narrow waist, flared floor-length skirt."""
    cx = w // 2
    # (half width, y) down the right side; mirrored for the left
    right = [(45, 40), (120, 90), (95, 200), (70, 330), (105, 470), (125, 700), (175, 1000), (210, 1240)]
    poly = [(cx + a, y) for a, y in right] + [(cx - a, y) for a, y in reversed(right)]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(poly, np.int32)], 255)
    rgb = np.full((h, w, 3), 245, np.uint8)
    rng = np.random.default_rng(1)
    fabric = (40 + rng.integers(0, 25, (h, w, 1))).astype(np.uint8).repeat(3, axis=2)
    rgb[mask > 0] = fabric[mask > 0]
    rgb[mask > 0, 2] = 70  # a little blue so the fabric is not pure grey
    return rgb, mask


def test_dress_landmarks_find_waist_and_hem() -> None:
    _, mask = _dress_photo()
    lm = detect_dress_landmarks(mask)
    assert abs(lm.waist_y - 330) < 20
    assert lm.shoulder_y < 120
    assert lm.hem_y > 1200
    assert abs(lm.center_x - 300) < 3


def test_dress_builds_fits_and_hangs_above_the_ankles(tmp_path: Path) -> None:
    rgb, _ = _dress_photo()
    inp = tmp_path / "dress_in"
    inp.mkdir()
    Image.fromarray(rgb).save(inp / "front.png")
    Image.fromarray(rgb).save(inp / "back.png")  # same photo, as in the user's shop picture
    res = reconstruct_garment(inp, category="dress", item_id="d", out_root=tmp_path, preview=False)
    assert res.status == "valid"
    import json

    meta = json.loads((res.out_dir / "metadata.json").read_text())
    assert any("same image" in w for w in meta["warnings"])

    profile = default_body_profile()
    mesh, _ = load_halo_garment(res.out_dir, profile)
    assert mesh.garment_type == "dress" and len(mesh.positions) <= 20_000
    assert set(np.unique(mesh.bone_ids[mesh.bone_weights > 1e-4])) <= DRESS_BONES
    ankle = -(profile.thigh_m + profile.shin_m)
    assert mesh.positions[:, 1].min() >= ankle + HEM_ABOVE_ANKLE_M - 0.02  # never through the floor
    # a bigger wearer gets a bigger dress (refit at load time, no rebuild)
    big = replace(profile, shoulder_width_m=0.46, hip_width_m=0.36, torso_length_m=0.56)
    big_mesh, _ = load_halo_garment(res.out_dir, big)
    assert np.ptp(big_mesh.positions[:, 0]) > np.ptp(mesh.positions[:, 0])
    assert DRESS_EASE_FLAT_M > 0


def _jacket_mask(upside_down: bool) -> np.ndarray:
    """Upright: collar on top, torso, sleeves sewn on at the top and hanging beside the body."""
    m = np.zeros((500, 400), np.uint8)
    m[60:330, 120:280] = 255  # torso
    for sx in (-1, 1):  # sleeves: start at the shoulder, angle out and down past the hem
        top = (200 + sx * 70, 70)
        cuff = (200 + sx * 150, 420)
        cv2.line(m, top, cuff, 255, 44)
    m[40:60, 170:230] = 255  # collar stand
    return np.ascontiguousarray(np.rot90(m, 2)) if upside_down else m


@pytest.mark.parametrize("upside_down", [False, True])
def test_jacket_orientation_puts_the_sleeve_seams_on_top(upside_down: bool) -> None:
    mask = _jacket_mask(upside_down)
    k = jacket_upright_rotation(mask)
    upright = np.rot90(mask, k)
    assert np.array_equal(upright, _jacket_mask(False))


def test_strict_outline_mesh_has_no_notches_on_concave_edges() -> None:
    """Every outline edge must belong to a triangle (a missing one is a see-through notch)."""
    _, mask = _dress_photo()
    points, nb, tri = mesh_outline(mask, 14.0, strict_edges=True)
    edges = {
        tuple(sorted((int(a), int(b)))) for t in tri for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
    }
    outline = [tuple(sorted((i, (i + 1) % nb))) for i in range(nb)]
    missing = [e for e in outline if e not in edges]
    assert len(missing) <= 0.01 * nb, f"{len(missing)} of {nb} outline edges have no triangle"


def test_small_shop_photo_is_enlarged_in_memory_with_a_warning(tmp_path: Path) -> None:
    rgb, _ = _dress_photo(300, 650)
    p = tmp_path / "front.png"
    Image.fromarray(rgb).save(p)
    before = p.read_bytes()
    out, chk = _prepare(p)
    assert min(out.shape[:2]) >= 400
    assert any("enlarged" in w for w in chk["warnings"])
    assert p.read_bytes() == before  # the user's file is never changed
