from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tryon.body import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    BodyProfile,
    BodyState,
)
from tryon.garments import (
    MAX_GARMENT_VERTICES,
    MAX_TEXTURE_SIZE,
    NUM_BONES,
    GarmentRig,
    build_bind_joints,
    default_body_profile,
    discover_glb_garments,
    extract_glb_embedded_texture,
    generate_garment,
    infer_glb_spec,
    load_garment_spec,
    load_or_generate_garment,
    load_or_generate_glb_garment,
)
from tryon.pose import NUM_LANDMARKS
from tryon.render.camera_math import to_gl_matrix_array
from tryon.render.renderer import ModernGLRenderer, RenderConfig


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


@pytest.mark.parametrize("garment_type", ["tshirt", "longsleeve", "pants"])
def test_garment_integrity_budget_and_weights(garment_type: str):
    profile = default_body_profile()
    spec = load_garment_spec(garment_type)
    mesh = generate_garment(spec, profile)

    assert 100 < mesh.vertex_count <= MAX_GARMENT_VERTICES
    assert mesh.triangle_count > 100
    assert np.all(np.isfinite(mesh.positions))
    assert np.all(np.isfinite(mesh.normals))
    assert np.all(np.isfinite(mesh.uvs))
    assert np.all(np.isfinite(mesh.bone_weights))

    # Unit normals.
    norms = np.linalg.norm(mesh.normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Skinning weights sum to 1 and reference valid bones.
    assert int(mesh.bone_ids.max()) < NUM_BONES
    assert np.all(mesh.bone_weights >= 0.0)
    assert np.allclose(mesh.bone_weights.sum(axis=1), 1.0, atol=1e-5)

    # Indices strictly within vertex count.
    assert int(mesh.indices.max()) < mesh.vertex_count


def test_torso_and_pelvis_normals_face_outward():
    profile = default_body_profile()
    # Procedural t-shirt (mesh_file=None) and procedural pants must have outward normals.
    t_spec = load_garment_spec("tshirt")
    t_proc_spec = t_spec.__class__(**{**t_spec.__dict__, "mesh_file": None})
    p_spec = load_garment_spec("pants")
    for spec in (t_proc_spec, p_spec):
        mesh = generate_garment(spec, profile)
        n_rings = (spec.torso_rings if spec.garment_type == "tshirt" else spec.pelvis_rings) + 1
        n_core = n_rings * (spec.radial_segments + 1)
        pos = mesh.positions[:n_core]
        nrm = mesh.normals[:n_core]
        radial = np.stack([pos[:, 0], np.zeros_like(pos[:, 1]), pos[:, 2]], axis=1)
        r_len = np.linalg.norm(radial, axis=1, keepdims=True)
        radial_unit = radial / np.maximum(r_len, 1e-6)
        dots = np.sum(radial_unit * nrm, axis=1)
        assert float(np.mean(dots)) > 0.75


def test_front_back_uv_seam_split():
    profile = default_body_profile()
    spec = load_garment_spec("tshirt")
    mesh = generate_garment(spec, profile)
    pos = mesh.positions
    uv_u = mesh.uvs[:, 0]

    front = pos[:, 2] > 0.02
    back = pos[:, 2] < -0.02
    assert np.any(front) and np.any(back)
    assert np.all((uv_u[front] >= 0.0) & (uv_u[front] <= 0.5))
    assert np.all((uv_u[back] >= 0.5) & (uv_u[back] <= 1.0))


def test_glb_tshirt_loads_within_budget_and_skins():
    profile = default_body_profile()
    spec = load_garment_spec("tshirt")
    assert spec.mesh_file is not None
    mesh = generate_garment(spec, profile)
    # Decimated sculpted .glb must have high detail (> 3k verts) yet strictly respect <= 20k budget.
    assert 3000 < mesh.vertex_count <= MAX_GARMENT_VERTICES
    assert np.all(np.isfinite(mesh.positions))
    assert np.all(np.isfinite(mesh.normals))
    assert np.allclose(mesh.bone_weights.sum(axis=1), 1.0, atol=1e-5)
    assert mesh.ao is not None
    assert mesh.ao.shape == (mesh.vertex_count,)
    assert float(mesh.ao.min()) >= 0.50 and float(mesh.ao.max()) <= 1.0
    assert float(np.std(mesh.ao)) > 0.01  # real fold contrast baked in


def test_glb_longsleeve_loads_within_budget_and_renders():
    profile = default_body_profile()
    spec = load_garment_spec("longsleeve")
    assert spec.mesh_file is not None
    assert math.isclose(spec.bind_arm_angle_deg, 52.0, abs_tol=1e-3)
    mesh = generate_garment(spec, profile)
    assert 3000 < mesh.vertex_count <= MAX_GARMENT_VERTICES
    assert math.isclose(mesh.bind_arm_angle_deg, 52.0, abs_tol=1e-3)
    assert np.all(np.isfinite(mesh.positions))
    assert np.all(np.isfinite(mesh.normals))
    assert np.allclose(mesh.bone_weights.sum(axis=1), 1.0, atol=1e-5)
    assert mesh.ao is not None
    assert float(mesh.ao.min()) >= 0.50 and float(mesh.ao.max()) <= 1.0
    # Forearm bones (4 = left forearm, 6 = right forearm) must receive sleeve weights.
    has_l_forearm = np.any((mesh.bone_ids == 4) & (mesh.bone_weights > 0.1))
    has_r_forearm = np.any((mesh.bone_ids == 6) & (mesh.bone_weights > 0.1))
    assert has_l_forearm and has_r_forearm
    # Fitted long-sleeve cuffs must end near the bind wrist (not 15 cm past fingers).
    bind_wr_x = float(build_bind_joints(profile, arm_angle_deg=spec.bind_arm_angle_deg)[LEFT_WRIST, 0])
    assert abs(float(mesh.positions[:, 0].max()) - bind_wr_x) < 0.04

    w, h = 480, 360
    bg = np.full((h, w, 3), 235, dtype=np.uint8)
    bind_joints = build_bind_joints(profile)
    renderer = ModernGLRenderer(RenderConfig(width=w, height=h, vsync=False, visible=False))
    try:
        renderer.set_garments([(mesh, spec.default_color)], profile)
        renderer.view_mode = "garments"
        state = BodyState(
            t=1.0,
            joints=bind_joints,
            visibility=np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32),
            yaw=0.0,
            facing_front=True,
            root_screen_px=(w * 0.5, h * 0.54),
            depth_m=2.1,
            mask=None,
            image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
            hip_center=np.zeros(3, dtype=np.float32),
            shoulder_center=np.array([0.0, profile.torso_length_m, 0.0], dtype=np.float32),
            neck=np.array([0.0, profile.torso_length_m + 0.05, 0.0], dtype=np.float32),
            spine=np.array([0.0, profile.torso_length_m * 0.5, 0.0], dtype=np.float32),
            tracking_confidence=1.0,
        )
        renderer.render_frame(1, bg, state, swap_buffers=False)
        rgb = renderer.read_framebuffer_rgb()
        non_bg = np.any(np.abs(rgb.astype(np.int16) - 235) > 25, axis=2)
        assert int(np.sum(non_bg)) > 1500
    finally:
        renderer.close()


def test_universal_glb_discovery_embedded_texture_and_zero_yaml_inference(tmp_path: Path):
    glbs = discover_glb_garments()
    names = [p.name for p in glbs]
    assert "tshirt.glb" in names and "longsleeve.glb" in names

    ls_path = next(p for p in glbs if p.name == "longsleeve.glb")
    ts_path = next(p for p in glbs if p.name == "tshirt.glb")

    # Embedded PBR baseColor + normal + ORM extracted & clamped <= 1024x1024 for textured .glb.
    ls_tex = extract_glb_embedded_texture(ls_path, cache_dir=tmp_path / "tex")
    assert ls_tex is not None
    assert ls_tex.width <= MAX_TEXTURE_SIZE and ls_tex.height <= MAX_TEXTURE_SIZE
    assert ls_tex.normal_rgb is not None and ls_tex.normal_rgb.shape[0] <= MAX_TEXTURE_SIZE
    assert ls_tex.orm_rgb is not None and ls_tex.orm_rgb.shape[0] <= MAX_TEXTURE_SIZE
    assert extract_glb_embedded_texture(ts_path, cache_dir=tmp_path / "tex") is None

    # Zero-YAML auto-inference (empty config_dir) must still detect longsleeve + A-pose arm angle.
    inferred = infer_glb_spec(ls_path, config_dir=tmp_path / "empty_cfg")
    assert inferred.garment_type == "longsleeve"
    assert 35.0 <= inferred.bind_arm_angle_deg <= 75.0

    # End-to-end load_or_generate_glb_garment returns mesh + embedded texture.
    profile = default_body_profile()
    _, mesh, tex = load_or_generate_glb_garment(
        ls_path, profile, cache_dir=tmp_path / "mesh", texture_cache_dir=tmp_path / "tex"
    )
    assert mesh.vertex_count <= MAX_GARMENT_VERTICES
    assert tex is not None and tex.cache_path is not None and tex.cache_path.exists()
    assert mesh.metadata.category == "longsleeve"
    assert mesh.metadata.source_vertex_count > 0
    assert mesh.metadata.calibration_status in {"calibrated", "fallback-review"}


def test_all_discovered_glbs_have_bounded_metadata_and_meshes():
    profile = default_body_profile()
    for glb_path in discover_glb_garments():
        _, mesh, _ = load_or_generate_glb_garment(glb_path, profile, cache_dir=Path("data/cache/garments"))
        assert mesh.vertex_count <= MAX_GARMENT_VERTICES
        assert mesh.metadata.source_vertex_count > 0
        assert mesh.metadata.source_triangle_count > 0
        assert len(mesh.metadata.source_bounds_m) == 6


def test_low_vis_elbows_fall_back_to_natural_hang():
    profile = default_body_profile()
    rig = GarmentRig(profile)
    wild = rig.bind_joints.copy()
    # Wildly misplaced off-screen elbow with low visibility should be sanitized.
    wild[LEFT_ELBOW] = wild[LEFT_SHOULDER] + np.array([0.30, 0.30, 0.0], dtype=np.float32)
    vis = np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32)
    vis[LEFT_ELBOW] = 0.10
    skin = rig.compute_skin_matrices(wild, visibility=vis)
    assert np.all(np.isfinite(skin))
    # Upper arm rotation should stay close to identity (relaxed hanging), not flipped upward.
    assert float(skin[3, 1, 1]) > 0.95


def test_low_vis_or_upward_knees_fall_back_to_natural_downward_legs():
    profile = default_body_profile()
    rig = GarmentRig(profile)
    wild = rig.bind_joints.copy()
    # Hallucinated off-screen knee & ankle shooting above the head.
    wild[LEFT_KNEE] = wild[LEFT_HIP] + np.array([0.05, 0.85, 0.0], dtype=np.float32)
    wild[LEFT_ANKLE] = wild[LEFT_KNEE] + np.array([0.02, 0.45, 0.0], dtype=np.float32)
    vis = np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32)
    vis[LEFT_KNEE] = 0.10
    vis[LEFT_ANKLE] = 0.10
    skin = rig.compute_skin_matrices(wild, visibility=vis)
    assert np.all(np.isfinite(skin))
    # Thigh (bone 7) and shin (bone 8) must stay pointing downward (near identity), not flipped up.
    assert float(skin[7, 1, 1]) > 0.95
    assert float(skin[8, 1, 1]) > 0.95


def test_garment_scales_with_body_measurements():
    small = BodyProfile(0.32, 0.26, 0.42, 0.24, 0.21, 0.38, 0.36)
    large = BodyProfile(0.46, 0.36, 0.58, 0.33, 0.29, 0.49, 0.47)

    for gtype in ("tshirt", "pants"):
        spec = load_garment_spec(gtype)
        m_small = generate_garment(spec, small)
        m_large = generate_garment(spec, large)
        span_small = np.ptp(m_small.positions, axis=0)
        span_large = np.ptp(m_large.positions, axis=0)
        assert span_large[0] > span_small[0] * 1.15
        assert span_large[1] > span_small[1] * 1.15


def test_tshirt_layers_outside_pants_at_waist():
    profile = default_body_profile()
    tshirt = generate_garment(load_garment_spec("tshirt"), profile)
    pants = generate_garment(load_garment_spec("pants"), profile)

    # Compare torso/pelvis max Z thickness around waist height (y in [-0.04, 0.04]).
    t_waist = tshirt.positions[np.abs(tshirt.positions[:, 1]) < 0.04]
    p_waist = pants.positions[np.abs(pants.positions[:, 1]) < 0.04]
    assert float(np.max(np.abs(t_waist[:, 2]))) > float(np.max(np.abs(p_waist[:, 2])))


def test_determinism_and_npz_disk_cache(tmp_path: Path):
    profile = default_body_profile()
    _, m1 = load_or_generate_garment("tshirt", profile, cache_dir=tmp_path)
    cache_files = list(tmp_path.glob("*.npz"))
    assert len(cache_files) == 1

    # Second call hits disk cache and returns bit-identical arrays.
    _, m2 = load_or_generate_garment("tshirt", profile, cache_dir=tmp_path)
    assert np.array_equal(m1.positions, m2.positions)
    assert np.array_equal(m1.normals, m2.normals)
    assert np.array_equal(m1.bone_ids, m2.bone_ids)
    assert np.array_equal(m1.bone_weights, m2.bone_weights)
    assert np.array_equal(m1.indices, m2.indices)


def test_rig_bind_pose_identity_and_60_deg_turn():
    profile = default_body_profile()
    rig = GarmentRig(profile)

    # Exact bind pose -> all 11 skinning matrices equal identity.
    skin_id = rig.compute_skin_matrices(rig.bind_joints)
    assert skin_id.shape == (NUM_BONES, 4, 4)
    for i in range(NUM_BONES):
        assert np.allclose(skin_id[i], np.eye(4, dtype=np.float32), atol=1e-4)

    # 60-degree turn + raised left arm -> finite, valid matrices and arm rotates upward.
    turned = (rig.bind_joints @ _rot_y(60.0).T).astype(np.float32)
    turned[LEFT_ELBOW] = turned[LEFT_SHOULDER] + np.array([0.25, 0.12, 0.05], dtype=np.float32)
    turned[LEFT_WRIST] = turned[LEFT_ELBOW] + np.array([0.18, 0.14, 0.08], dtype=np.float32)
    skin_turn = rig.compute_skin_matrices(turned)
    assert np.all(np.isfinite(skin_turn))

    # Packing to GL matrix array transposes and pads to 16 matrices.
    packed = to_gl_matrix_array(skin_id, pad_to=16)
    unpacked = np.frombuffer(packed, dtype=np.float32).reshape((16, 4, 4))
    assert np.allclose(unpacked[15], np.eye(4, dtype=np.float32))


def test_offscreen_gl_renders_tshirt_and_pants_front_and_side():
    w, h = 480, 360
    bg = np.full((h, w, 3), 235, dtype=np.uint8)
    profile = default_body_profile()
    t_spec, tshirt = load_or_generate_garment("tshirt", profile)
    p_spec, pants = load_or_generate_garment("pants", profile)
    bind_joints = build_bind_joints(profile)

    renderer = ModernGLRenderer(RenderConfig(width=w, height=h, vsync=False, visible=False))
    try:
        renderer.set_garments([(pants, p_spec.default_color), (tshirt, t_spec.default_color)], profile)
        renderer.view_mode = "garments"
        for frame_id, deg in enumerate((0.0, 60.0), start=1):
            joints = (bind_joints @ _rot_y(deg).T).astype(np.float32)
            state = BodyState(
                t=float(frame_id),
                joints=joints,
                visibility=np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32),
                yaw=math.radians(deg),
                facing_front=True,
                root_screen_px=(w * 0.5, h * 0.54),
                depth_m=2.1,
                mask=None,
                image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
                hip_center=np.zeros(3, dtype=np.float32),
                shoulder_center=np.array([0.0, profile.torso_length_m, 0.0], dtype=np.float32),
                neck=np.array([0.0, profile.torso_length_m + 0.05, 0.0], dtype=np.float32),
                spine=np.array([0.0, profile.torso_length_m * 0.5, 0.0], dtype=np.float32),
                tracking_confidence=1.0,
            )
            renderer.render_frame(frame_id, bg, state, swap_buffers=False)
            rgb = renderer.read_framebuffer_rgb()
            # Ensure colored garment pixels actually rendered over the light-gray background.
            non_bg = np.any(np.abs(rgb.astype(np.int16) - 235) > 25, axis=2)
            assert int(np.sum(non_bg)) > 1500
    finally:
        renderer.close()
