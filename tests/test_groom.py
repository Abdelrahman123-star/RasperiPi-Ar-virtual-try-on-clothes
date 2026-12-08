"""Garment grooming: de-lighting, relief/material maps, edge cleanup, GLB round trip, loader switch."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from fixtures.synthetic_tshirt import render_pair
from tryon.garments.halo_loader import load_halo_garment
from tryon.garments.skeleton import default_body_profile
from tryon.reconstruct.gltf_io import read_halo_glb
from tryon.reconstruct.groom import FABRICS, groom_cell
from tryon.reconstruct.images import EDGE_TRIM_PX, clean_texture_mask
from tryon.reconstruct.pipeline import ScaleInput, reconstruct_tshirt

PX_PER_M = 1000.0  # 1 mm per pixel


def _lit_garment() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Light-grey fabric under a strong left->right light gradient, a red logo, a thin seam."""
    h, w = 400, 300
    mask = np.zeros((h, w), np.uint8)
    mask[20:380, 20:280] = 255
    base = np.full((h, w, 3), (205, 205, 200), np.float32)
    light = np.linspace(0.6, 1.15, w, dtype=np.float32)[None, :, None]  # baked room light
    logo = np.zeros((h, w), bool)
    logo[120:200, 110:190] = True
    base[logo] = (200, 30, 40)
    seam = np.zeros((h, w), bool)
    seam[300:302, 40:260] = True  # stitching line
    base[seam] *= 0.7
    rgb = np.clip(base * light, 0, 255).astype(np.uint8)
    return rgb, mask, logo, seam


def test_delighting_removes_baked_light_and_keeps_the_logo() -> None:
    rgb, mask, logo, _ = _lit_garment()
    out, normal, orm, met = groom_cell(rgb, mask, PX_PER_M, FABRICS["tshirt"])
    assert met["light_variation_after"] < 0.3 * met["light_variation_before"]
    fab = (mask > 0) & ~logo
    left = out[60:100, 40:80][..., 1].mean()
    right = out[60:100, 220:260][..., 1].mean()
    assert abs(left - right) < 0.08 * right  # was ~2x apart before
    lg = out[logo].astype(float).mean(axis=0)
    assert lg[0] > 2.5 * lg[1] and lg[0] > 2.5 * lg[2]  # logo still clearly red
    assert out[fab].std(axis=0).mean() < rgb[fab].std(axis=0).mean()
    # maps: valid encodings, flat where the fabric is plain, roughness constant
    n = normal.astype(np.float32) / 127.5 - 1.0
    assert np.allclose(np.linalg.norm(n, axis=2), 1.0, atol=0.03)
    assert np.all(normal[mask == 0] == np.array([128, 128, 255])) or np.median(n[..., 2][mask == 0]) > 0.99
    assert len(np.unique(orm[..., 1])) == 1 and np.all(orm[..., 2] == 0)


def test_relief_marks_seams_more_than_print_edges() -> None:
    rgb, mask, logo, seam = _lit_garment()
    _, normal, _, _ = groom_cell(rgb, mask, PX_PER_M, FABRICS["tshirt"])
    tilt = 1.0 - (normal[..., 2].astype(np.float32) / 127.5 - 1.0)
    near_seam = cv2.dilate(seam.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    logo_edge = cv2.dilate(logo.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    logo_edge &= ~(cv2.erode(logo.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    assert tilt[near_seam].max() > 0.01
    assert tilt[near_seam].max() > 3.0 * tilt[logo_edge].max()


def test_clean_texture_mask_drops_background_fringe_keeps_edge_details() -> None:
    h, w = 300, 240
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[:] = (196, 180, 150)  # beige carpet
    rgb[::4, ::3] = (150, 150, 150)  # some grey pile
    mask = np.zeros((h, w), np.uint8)
    mask[30:270, 40:200] = 255
    rgb[30:270, 40:200] = (50, 75, 125)  # denim
    rgb[30:45, 40:200] = (30, 45, 85)  # darker waistband along the top edge
    rgb[100:200, 40:46] = (196, 180, 150)  # carpet fringe inside the outline on the left edge
    out = clean_texture_mask(rgb, mask)
    assert np.count_nonzero(out[100:200, 40:46]) < 0.2 * 600  # fringe dropped
    t = EDGE_TRIM_PX  # documented texture-only edge trim
    assert np.count_nonzero(out[30 + t : 44, 50:190]) > 0.95 * (14 - t) * 140  # waistband kept
    assert np.count_nonzero(out[60:240, 60:180]) == 180 * 120  # interior untouched


@pytest.fixture(scope="module")
def groomed_item(tmp_path_factory) -> Path:  # noqa: ANN001
    root = tmp_path_factory.mktemp("groom")
    inp = root / "in"
    inp.mkdir()
    f, b = render_pair()
    Image.fromarray(f).save(inp / "front.png")
    Image.fromarray(b).save(inp / "back.png")
    res = reconstruct_tshirt(
        inp, item_id="g", scale=ScaleInput(chest_width_cm=52.0), out_root=root, preview=False
    )
    assert res.status == "valid"
    return res.out_dir


def test_glb_carries_groomed_maps_and_raw_atlas(groomed_item) -> None:  # noqa: ANN001
    g = read_halo_glb(groomed_item / "garment.glb")
    assert g.normal_rgb is not None and g.orm_rgb is not None and g.raw_rgb is not None
    assert g.normal_rgb.shape == g.texture_rgb.shape == g.raw_rgb.shape
    assert not np.array_equal(g.texture_rgb, g.raw_rgb)
    import json

    meta = json.loads((groomed_item / "metadata.json").read_text(encoding="utf-8"))
    assert meta["grooming"]["applied"] is True


def test_loader_switches_between_groomed_and_raw(groomed_item) -> None:  # noqa: ANN001
    prof = default_body_profile()
    _, t_groomed = load_halo_garment(groomed_item, prof)
    _, t_raw = load_halo_garment(groomed_item, prof, groomed=False)
    assert t_groomed.normal_rgb is not None and t_groomed.orm_rgb is not None
    assert t_raw.normal_rgb is None and t_raw.orm_rgb is None
    g = read_halo_glb(groomed_item / "garment.glb")
    assert np.array_equal(t_raw.rgb, g.raw_rgb) and np.array_equal(t_groomed.rgb, g.texture_rgb)


def test_ungroomed_build_has_no_maps(tmp_path) -> None:  # noqa: ANN001
    inp = tmp_path / "in"
    inp.mkdir()
    f, b = render_pair()
    Image.fromarray(f).save(inp / "front.png")
    Image.fromarray(b).save(inp / "back.png")
    res = reconstruct_tshirt(
        inp, item_id="r", scale=ScaleInput(chest_width_cm=52.0), out_root=tmp_path, preview=False, groom=False
    )
    g = read_halo_glb(res.out_dir / "garment.glb")
    assert g.normal_rgb is None and g.raw_rgb is None
    _, tex = load_halo_garment(res.out_dir, default_body_profile())
    assert tex.normal_rgb is None and np.array_equal(tex.rgb, g.texture_rgb)
