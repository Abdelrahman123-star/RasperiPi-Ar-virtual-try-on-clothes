"""Stage B: T-shirt reconstruction pipeline on the synthetic photo pair (no real user photos)."""

from __future__ import annotations

import json
import socket
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from fixtures.synthetic_tshirt import render_pair
from tryon.garments.halo_loader import HaloGarmentError, load_halo_garment
from tryon.garments.skeleton import BONE_NAMES, NUM_BONES, default_body_profile
from tryon.reconstruct.gltf_io import read_halo_glb, write_halo_glb
from tryon.reconstruct.images import align_back_to_front, segment_garment
from tryon.reconstruct.landmarks import detect_tee_landmarks
from tryon.reconstruct.pipeline import ReconstructionError, ScaleInput, reconstruct_tshirt


@pytest.fixture(scope="module")
def pair() -> tuple[np.ndarray, np.ndarray]:
    return render_pair()


@pytest.fixture(scope="module")
def item(pair, tmp_path_factory, monkeypatch_module) -> Path:  # noqa: ANN001
    root = tmp_path_factory.mktemp("tee")
    inp = root / "in"
    inp.mkdir()
    Image.fromarray(pair[0]).save(inp / "front.png")
    Image.fromarray(pair[1]).save(inp / "back.png")
    res = reconstruct_tshirt(
        inp, item_id="t1", scale=ScaleInput(chest_width_cm=52.0), out_root=root / "w", preview=False
    )
    assert res.status == "valid"
    return res.out_dir


@pytest.fixture(scope="module")
def monkeypatch_module():  # noqa: ANN201
    """Fail the test if the pipeline opens any network connection (privacy: photos stay local)."""
    mp = pytest.MonkeyPatch()

    def _blocked(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("network access attempted during reconstruction")

    mp.setattr(socket.socket, "connect", _blocked)
    yield mp
    mp.undo()


def test_segmentation_and_alignment(pair) -> None:  # noqa: ANN001
    f, b = pair
    sf, sb = segment_garment(f), segment_garment(b)
    assert sf.check.ok and sb.check.ok
    al = align_back_to_front(sf.mask, b, sb.mask)
    assert al.iou > 0.97


def test_landmarks_match_truth(pair) -> None:  # noqa: ANN001
    f, _ = pair
    lm = detect_tee_landmarks(segment_garment(f).mask, cv2.cvtColor(f, cv2.COLOR_RGB2GRAY))
    # ground truth from the fixture geometry (12 px/cm): hem y 1002, armpits x 288/912 y 426
    assert abs(lm.hem_left[1] - 1002) < 12 and abs(lm.hem_right[1] - 1002) < 12
    assert abs(lm.sleeve_left.armpit[0] - 288) < 15 and abs(lm.sleeve_right.armpit[0] - 912) < 15
    assert abs(lm.sleeve_left.armpit[1] - 426) < 18
    assert abs(lm.center_x - 600) < 6


def test_outputs_and_metadata(item: Path) -> None:
    for name in (
        "garment.glb",
        "metadata.json",
        "garment.cloth.json",
        "garment.cloth.npz",
        "texture_front.png",
    ):
        assert (item / name).exists(), name
    assert (item / "input" / "front.png").exists()
    meta = json.loads((item / "metadata.json").read_text(encoding="utf-8"))
    assert meta["validation"]["ok"]
    m = meta["measurements_cm"]
    assert abs(m["body_length_cm"] - 72.0) < 2.0
    assert abs(m["front_neck_drop_cm"] - 9.0) < 1.5
    assert meta["validation"]["metrics"]["seam_gap_max_m"] < 1e-4
    assert meta["validation"]["metrics"]["torso_inside_body_fraction"] < 0.02


def test_glb_skin_and_layout(item: Path) -> None:
    g = read_halo_glb(item / "garment.glb")
    assert g.joint_names == list(BONE_NAMES)
    assert g.joints.max() < NUM_BONES
    assert np.allclose(g.weights.sum(axis=1), 1.0, atol=1e-4)
    assert np.all(g.weights[:, 2:] == 0)
    n = g.extras["n_outer"]
    assert len(g.positions) == 2 * n
    assert np.array_equal(g.panel[:n, :3], g.panel[n:, :3])
    assert g.texture_rgb.shape[1] <= 1024 and g.texture_rgb.shape[0] <= 1024
    for f, ib in zip(g.bind_frames, g.inverse_bind, strict=True):
        assert np.allclose(f @ ib, np.eye(4), atol=1e-4)


def test_loader_and_refit(item: Path) -> None:
    prof = default_body_profile()
    mesh, tex = load_halo_garment(item, prof)
    assert mesh.garment_type == "tshirt" and mesh.layer == 1
    assert mesh.bone_ids.shape == (mesh.vertex_count, 2)
    assert np.allclose(mesh.bone_weights.sum(axis=1), 1.0, atol=1e-5)
    assert mesh.uvs.min() >= 0.0 and mesh.uvs.max() <= 1.0
    assert tex.rgb.shape[1] == 1024
    # front of the garment is in front of the body (+Z) and the top reaches the shoulders
    big = replace(prof, shoulder_width_m=0.44, torso_length_m=0.55)
    mesh2, _ = load_halo_garment(item, big)
    assert mesh2.vertex_count == mesh.vertex_count
    assert np.array_equal(mesh2.bone_ids, mesh.bone_ids)
    assert mesh2.positions[:, 1].max() > mesh.positions[:, 1].max() + 0.03


def test_loader_rejects_tampered_files(item: Path, tmp_path: Path) -> None:
    g = read_halo_glb(item / "garment.glb")
    bad_names = replace(g, joint_names=[*g.joint_names[:-1], "Armature"])
    d1 = tmp_path / "a"
    d1.mkdir()
    write_halo_glb(d1 / "garment.glb", bad_names)
    with pytest.raises(HaloGarmentError, match="skeleton"):
        load_halo_garment(d1, default_body_profile())

    panel = g.panel.copy()
    panel[[0, 1]] = panel[[1, 0]]  # vertex order changed after export
    d2 = tmp_path / "b"
    d2.mkdir()
    write_halo_glb(d2 / "garment.glb", replace(g, panel=panel))
    with pytest.raises(HaloGarmentError, match="hash"):
        load_halo_garment(d2, default_body_profile())

    d3 = tmp_path / "c"
    d3.mkdir()
    write_halo_glb(d3 / "garment.glb", replace(g, extras={**g.extras, "status": "invalid"}))
    with pytest.raises(HaloGarmentError, match="status"):
        load_halo_garment(d3, default_body_profile())


def test_cached_rerun_and_missing_photo(item: Path, tmp_path: Path) -> None:
    res = reconstruct_tshirt(
        item / "input",
        item_id="t1",
        scale=ScaleInput(chest_width_cm=52.0),
        out_root=item.parent,
        preview=False,
    )
    # inputs were copied, so the copy has the same bytes and settings -> cache hit
    assert res.cached
    with pytest.raises(ReconstructionError, match="back"):
        (tmp_path / "front.png").write_bytes((item / "input" / "front.png").read_bytes())
        reconstruct_tshirt(tmp_path, out_root=tmp_path / "w", preview=False)


def test_fit_to_body_sizes_chest_to_wearer(pair, tmp_path: Path) -> None:  # noqa: ANN001
    from tryon.reconstruct.tshirt import TeeParams, fit_chest_flat_m

    inp = tmp_path / "in"
    inp.mkdir()
    Image.fromarray(pair[0]).save(inp / "front.png")
    Image.fromarray(pair[1]).save(inp / "back.png")
    res = reconstruct_tshirt(inp, item_id="fit", out_root=tmp_path / "w", preview=False)
    assert res.status == "valid"
    ex = read_halo_glb(res.out_dir / "garment.glb").extras
    assert ex["fit_mode"] == "fit_to_body"
    small = replace(default_body_profile(), shoulder_width_m=0.32, hip_width_m=0.28, torso_length_m=0.46)
    mesh_d, _ = load_halo_garment(res.out_dir, default_body_profile())
    mesh_s, _ = load_halo_garment(res.out_dir, small)
    # smaller wearer -> proportionally smaller garment (same photographed proportions)
    k = fit_chest_flat_m(small) / fit_chest_flat_m(default_body_profile())
    h_d = np.ptp(mesh_d.positions[:, 1])
    h_s = np.ptp(mesh_s.positions[:, 1])
    assert abs(h_s / h_d - k) < 0.03
    p = TeeParams.from_dict(ex["tee_params"])
    assert abs(ex["chest_flat_m"] - fit_chest_flat_m(default_body_profile())) < 1e-3
    assert p.hem_y_m < 0


def test_top_stays_visible_with_one_shoulder_hidden() -> None:
    from tryon.body import LEFT_SHOULDER, RIGHT_SHOULDER
    from tryon.pose import NUM_LANDMARKS
    from tryon.render.garment_pass import GarmentRenderPass

    vis = np.full(NUM_LANDMARKS, 0.9, np.float32)
    vis[RIGHT_SHOULDER] = 0.05  # turned sideways: far shoulder hidden
    assert GarmentRenderPass._should_draw(None, "tshirt", vis)  # noqa: SLF001
    vis[LEFT_SHOULDER] = 0.05
    assert not GarmentRenderPass._should_draw(None, "tshirt", vis)  # noqa: SLF001
