"""Jeans (trousers template) reconstruction on a synthetic photo pair, outfit layering, hip outline."""

from __future__ import annotations

import socket
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fixtures.synthetic_jeans import PATCH_BACK, PATCH_FRONT, PX_PER_CM, JeansTruth, render_pair
from fixtures.synthetic_tshirt import render_pair as render_tee_pair
from tryon.body import LEFT_HIP, RIGHT_HIP, BodyState, _measure_mask_hip_ratio
from tryon.garments.halo_loader import LAYER_TOP_OFFSET_M, layer_outfit, load_halo_garment
from tryon.garments.skeleton import (
    BONE_L_SHIN,
    BONE_L_THIGH,
    BONE_PELVIS,
    BONE_R_SHIN,
    BONE_R_THIGH,
    default_body_profile,
)
from tryon.reconstruct.gltf_io import read_halo_glb
from tryon.reconstruct.images import segment_garment
from tryon.reconstruct.pipeline import ScaleInput, detect_category, find_photo_pair, reconstruct_garment
from tryon.reconstruct.trousers import detect_trouser_landmarks
from tryon.reconstruct.validate import validate_trousers

TRUTH = JeansTruth()


@pytest.fixture(scope="module")
def pair() -> tuple[np.ndarray, np.ndarray]:
    return render_pair(TRUTH)


@pytest.fixture(scope="module")
def no_network():  # noqa: ANN201
    mp = pytest.MonkeyPatch()

    def _blocked(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("network access attempted during reconstruction")

    mp.setattr(socket.socket, "connect", _blocked)
    yield
    mp.undo()


def _write_inputs(
    root: Path, pair: tuple[np.ndarray, np.ndarray], names=("Jeansfront.png", "Jeansback.png")
) -> Path:  # noqa: ANN001
    inp = root / "in"
    inp.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pair[0]).save(inp / names[0])
    Image.fromarray(pair[1]).save(inp / names[1])
    return inp


@pytest.fixture(scope="module")
def measured_item(pair, tmp_path_factory, no_network) -> Path:  # noqa: ANN001
    root = tmp_path_factory.mktemp("jeans")
    res = reconstruct_garment(
        _write_inputs(root, pair),
        item_id="j1",
        scale=ScaleInput(waist_width_cm=TRUTH.waist_flat_cm),
        out_root=root / "w",
        preview=False,
    )
    assert res.status == "valid"
    return res.out_dir


@pytest.fixture(scope="module")
def fitted_item(pair, tmp_path_factory, no_network) -> Path:  # noqa: ANN001
    root = tmp_path_factory.mktemp("jeans_fit")
    res = reconstruct_garment(_write_inputs(root, pair), item_id="jf", out_root=root / "w", preview=False)
    assert res.status == "valid"
    return res.out_dir


def test_category_detection_and_photo_names(pair, tmp_path) -> None:  # noqa: ANN001
    assert detect_category(segment_garment(pair[0]).mask) == "jeans"
    assert detect_category(segment_garment(render_tee_pair()[0]).mask) == "tshirt"
    inp = _write_inputs(tmp_path, pair)
    f, b = find_photo_pair(inp)
    assert f.name == "Jeansfront.png" and b.name == "Jeansback.png"


def test_landmarks_match_truth(pair) -> None:  # noqa: ANN001
    lm = detect_trouser_landmarks(segment_garment(pair[0]).mask)
    top_px = 8.0 * PX_PER_CM
    rise_cm = (lm.crotch[1] - top_px) / PX_PER_CM
    assert abs(rise_cm - TRUTH.rise_cm) < 3.0
    assert lm.confidence["crotch"] == 1.0  # the synthetic legs separate right at the crotch
    waist_cm = abs(lm.waist_right[0] - lm.waist_left[0]) / PX_PER_CM
    assert abs(waist_cm - TRUTH.waist_flat_cm) < 1.5
    hem_cm = (max(lm.hem_bottom_y) - top_px) / PX_PER_CM
    assert abs(hem_cm - TRUTH.outseam_cm) < 1.5


def test_measured_jeans_outputs(measured_item) -> None:  # noqa: ANN001
    import json

    meta = json.loads((measured_item / "metadata.json").read_text(encoding="utf-8"))
    assert meta["category"] == "jeans"
    m = meta["measurements_cm"]
    assert abs(m["waist_flat_cm"] - TRUTH.waist_flat_cm) < 0.5
    assert abs(m["inseam_cm"] - (TRUTH.outseam_cm - TRUTH.rise_cm)) < 3.0
    assert abs(m["seat_flat_cm"] - TRUTH.seat_flat_cm) < 2.0
    assert meta["validation"]["metrics"]["hole_edges"] == 0
    g = read_halo_glb(measured_item / "garment.glb")
    assert g.extras["layer"] == 0 and "trouser_params" in g.extras
    used = set(np.unique(g.joints[:, :2][g.weights[:, :2] > 1e-4]).tolist())
    names = [g.joint_names[i] for i in used]
    assert set(names) <= {"pelvis", "l_thigh", "l_shin", "r_thigh", "r_shin"}


def test_front_and_back_marks_on_the_same_leg(measured_item) -> None:  # noqa: ANN001
    """Red front patch and yellow back patch are both on the wearer's left leg (+X)."""
    g = read_halo_glb(measured_item / "garment.glb")
    n = g.extras["n_outer"]
    tex = g.texture_rgb.astype(np.int32)
    h, w = tex.shape[:2]
    uv = g.uvs[:n]
    col = tex[np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1)]
    red = (col[:, 0] > 150) & (col[:, 1] < 90)
    yellow = (col[:, 0] > 170) & (col[:, 1] > 150) & (col[:, 2] < 110)
    side, x = g.panel[:n, 2], g.panel[:n, 0]
    assert red.sum() > 5 and yellow.sum() > 5
    assert np.all(side[red] > 0) and np.mean(x[red] > 0) > 0.95
    assert np.all(side[yellow] < 0) and np.mean(x[yellow] > 0) > 0.95
    # patches sit at their drawn heights (front higher than back)
    assert np.median(g.panel[:n, 1][red]) > np.median(g.panel[:n, 1][yellow])
    assert PATCH_FRONT[0][1] < PATCH_BACK[0][1]


def test_loader_fits_jeans_to_the_body(fitted_item) -> None:  # noqa: ANN001
    base = default_body_profile()
    mesh, tex = load_halo_garment(fitted_item, base)
    assert mesh.garment_type == "pants" and mesh.layer == 0 and tex.pattern == "photo"
    assert set(np.unique(mesh.bone_ids).tolist()) <= {
        BONE_PELVIS,
        BONE_L_THIGH,
        BONE_L_SHIN,
        BONE_R_THIGH,
        BONE_R_SHIN,
    }
    tall = replace(base, thigh_m=base.thigh_m * 1.15, shin_m=base.shin_m * 1.15)
    wide = replace(base, hip_width_m=base.hip_width_m * 1.2)
    m_tall, _ = load_halo_garment(fitted_item, tall)
    m_wide, _ = load_halo_garment(fitted_item, wide)

    def length(m) -> float:  # noqa: ANN001
        return float(np.ptp(m.positions[:, 1]))

    def hip_width(m) -> float:  # noqa: ANN001
        p = m.positions
        band = np.abs(p[:, 1]) < 0.03
        return float(np.ptp(p[band, 0]))

    assert length(m_tall) > length(mesh) + 0.05  # hem follows hip -> knee -> ankle
    assert hip_width(m_wide) > hip_width(mesh) + 0.01  # seat follows the hip landmarks
    # hem lands near the ankles of each body (crotch 6 cm below hips, hem 4 cm below ankles)
    for prof, m in ((base, mesh), (tall, m_tall)):
        assert abs(-m.positions[:, 1].min() - (prof.thigh_m + prof.shin_m + 0.04)) < 0.04


def test_validation_detects_holes(measured_item) -> None:  # noqa: ANN001
    g = read_halo_glb(measured_item / "garment.glb")
    prof = default_body_profile()
    tri = g.indices.reshape(-1, 3)
    n = g.extras["n_outer"]
    interior = np.all(g.panel[tri, 3] == 0, axis=1) & np.all(tri < n, axis=1)
    holed = np.delete(tri, np.flatnonzero(interior)[200:203], axis=0)
    args = (g.positions, g.normals, g.uvs, g.joints, g.weights)
    ok = validate_trousers(*args, tri, g.panel, g.texture_rgb.shape, prof)
    bad = validate_trousers(*args, holed, g.panel, g.texture_rgb.shape, prof)
    assert ok.ok, ok.errors
    assert any("holes" in e for e in bad.errors)


def test_layer_outfit_separates_top_and_bottom(fitted_item, tmp_path) -> None:  # noqa: ANN001
    from tryon.reconstruct.pipeline import reconstruct_tshirt

    tee_root = tmp_path / "tee"
    inp = _write_inputs(tee_root, render_tee_pair(), names=("front.png", "back.png"))
    tee = reconstruct_tshirt(inp, item_id="t", out_root=tee_root / "w", preview=False)
    prof = default_body_profile()
    top, _ = load_halo_garment(tee.out_dir, prof)
    bottom, _ = load_halo_garment(fitted_item, prof)
    new_top, new_bottom = layer_outfit([top, bottom])
    assert new_top.normal_offset_m == pytest.approx(top.normal_offset_m + LAYER_TOP_OFFSET_M)
    assert new_bottom.normal_offset_m == bottom.normal_offset_m  # never negative (inner shell)
    r0 = np.hypot(bottom.positions[:, 0], bottom.positions[:, 2])
    r1 = np.hypot(new_bottom.positions[:, 0], new_bottom.positions[:, 2])
    waist = bottom.positions[:, 1] > 0.02
    legs = bottom.positions[:, 1] < -0.15
    assert np.all(r1[waist] < r0[waist] - 0.005)
    assert np.allclose(new_bottom.positions[legs], bottom.positions[legs])
    assert layer_outfit([bottom])[0] is bottom  # alone: unchanged


def test_hip_outline_ratio_from_person_mask() -> None:
    mask = np.zeros((480, 640), np.uint8)
    joints = np.zeros((33, 2), np.float32)
    joints[:, 0], joints[:, 1] = 320.0, 100.0
    joints[LEFT_HIP] = (350.0, 300.0)
    joints[RIGHT_HIP] = (290.0, 300.0)  # joint span 60 px
    mask[250:350, 275:365] = 255  # outline 90 px wide at hip height -> ratio 1.5
    st = BodyState.__new__(BodyState)
    object.__setattr__(st, "mask", mask)
    object.__setattr__(st, "image_joints_px", joints)
    object.__setattr__(st, "frame_size_px", (640, 480))
    assert _measure_mask_hip_ratio(st) == pytest.approx(1.5, abs=0.04)
    mask[250:350, 0:640] = 255  # outline leaves the frame -> unknown
    assert _measure_mask_hip_ratio(st) is None
    assert default_body_profile().hip_width_ratio == 1.0


def test_hip_outline_ratio_with_inference_resolution_mask() -> None:
    """Live case: 1280x720 frame joints, MediaPipe mask at 256x144 (inference width)."""
    from tryon.body import LEFT_SHOULDER, RIGHT_SHOULDER, _measure_mask_chest_ratio

    joints = np.zeros((33, 2), np.float32)
    joints[:, 0], joints[:, 1] = 640.0, 200.0
    joints[LEFT_SHOULDER] = (720.0, 250.0)
    joints[RIGHT_SHOULDER] = (560.0, 250.0)  # span 160 px
    joints[LEFT_HIP] = (690.0, 500.0)
    joints[RIGHT_HIP] = (590.0, 500.0)  # span 100 px
    mask = np.zeros((144, 256), np.uint8)
    mask[40:110, 128 - 16 : 128 + 16] = 255  # torso 32 mask px = 160 frame px wide
    mask[90:110, 128 - 17 : 128 + 17] = 255  # hips 34 mask px = 170 frame px wide
    st = BodyState.__new__(BodyState)
    object.__setattr__(st, "mask", mask)
    object.__setattr__(st, "image_joints_px", joints)
    object.__setattr__(st, "frame_size_px", (1280, 720))
    assert _measure_mask_hip_ratio(st) == pytest.approx(1.7, abs=0.06)
    assert _measure_mask_chest_ratio(st) == pytest.approx(1.0, abs=0.05)
    object.__setattr__(st, "frame_size_px", (0, 0))  # unknown frame size: no guessing
    assert _measure_mask_hip_ratio(st) is None


def test_pants_drawn_when_hips_visible_but_knees_below_frame() -> None:
    from tryon.body import LEFT_KNEE, RIGHT_KNEE
    from tryon.render.garment_pass import GarmentRenderPass

    vis = np.ones(33, np.float32)
    vis[[LEFT_KNEE, RIGHT_KNEE]] = 0.05
    assert GarmentRenderPass._should_draw(None, "pants", vis)  # noqa: SLF001
    vis[LEFT_HIP] = 0.2
    assert not GarmentRenderPass._should_draw(None, "pants", vis)  # noqa: SLF001
