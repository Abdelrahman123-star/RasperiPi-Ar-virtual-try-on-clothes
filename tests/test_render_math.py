from __future__ import annotations

import math

import numpy as np
import pytest

from tryon.body import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    BodyState,
)
from tryon.pose import NUM_LANDMARKS
from tryon.render.camera_math import (
    body_root_world_pos,
    compute_frame_ambient_rgb,
    compute_frame_black_white_levels,
    compute_frame_light_dir,
    compute_frame_luminance,
    perspective_matrix,
    place_body_joints_in_camera_space,
    segment_transform_matrix,
    sphere_transform_matrix,
    to_gl_matrix,
    unproject_joint_at_depth,
)
from tryon.render.primitives import build_capsule_mesh, build_fullscreen_quad, build_sphere_mesh
from tryon.render.renderer import CapsuleRadii, ModernGLRenderer, RenderConfig


def test_perspective_matrix_projection_bounds():
    p = perspective_matrix(fov_horizontal_deg=70.0, aspect=16.0 / 9.0, near_m=0.1, far_m=20.0)
    # Center point at z=-2.0 projects to NDC (0, 0).
    clip = p @ np.array([0.0, 0.0, -2.0, 1.0], dtype=np.float32)
    ndc = clip[:3] / clip[3]
    assert np.allclose(ndc[:2], [0.0, 0.0], atol=1e-5)

    # Right edge of horizontal FOV at z=-1.0 projects to NDC x=+1.0.
    x_edge = math.tan(math.radians(35.0))
    clip_edge = p @ np.array([x_edge, 0.0, -1.0, 1.0], dtype=np.float32)
    assert math.isclose(clip_edge[0] / clip_edge[3], 1.0, abs_tol=1e-5)

    # Near and far planes map to NDC z = -1 and +1.
    clip_near = p @ np.array([0.0, 0.0, -0.1, 1.0], dtype=np.float32)
    clip_far = p @ np.array([0.0, 0.0, -20.0, 1.0], dtype=np.float32)
    assert math.isclose(clip_near[2] / clip_near[3], -1.0, abs_tol=1e-5)
    assert math.isclose(clip_far[2] / clip_far[3], 1.0, abs_tol=1e-5)


def test_perspective_matrix_invalid_inputs_raise():
    with pytest.raises(ValueError):
        perspective_matrix(0.0, 1.5)
    with pytest.raises(ValueError):
        perspective_matrix(70.0, 1.5, near_m=5.0, far_m=2.0)


def test_to_gl_matrix_transposes_to_column_major():
    m = np.arange(16, dtype=np.float32).reshape((4, 4))
    raw = to_gl_matrix(m)
    unpacked = np.frombuffer(raw, dtype=np.float32).reshape((4, 4))
    assert np.array_equal(unpacked, m.T)


def test_body_root_unprojection_round_trips_to_screen_pixel():
    w, h, fov, depth = 1280, 720, 70.0, 2.3
    target_px = (812.5, 410.0)
    pos = body_root_world_pos(target_px, w, h, depth, fov)
    assert math.isclose(pos[2], -depth, abs_tol=1e-5)

    p = perspective_matrix(fov, w / h, 0.1, 20.0)
    clip = p @ np.array([pos[0], pos[1], pos[2], 1.0], dtype=np.float32)
    ndc = clip[:3] / clip[3]
    u_px = (ndc[0] * 0.5 + 0.5) * w
    v_px = (0.5 - ndc[1] * 0.5) * h
    assert abs(u_px - target_px[0]) < 0.1
    assert abs(v_px - target_px[1]) < 0.1


def test_unproject_joint_at_depth_hits_exact_pixel():
    w, h, fov = 1280, 720, 70.0
    px = np.array([910.0, 480.0], dtype=np.float32)
    pt = unproject_joint_at_depth(px, z_cam=-1.35, frame_w=w, frame_h=h, fov_horizontal_deg=fov)
    p = perspective_matrix(fov, w / h, 0.1, 20.0)
    clip = p @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float32)
    ndc = clip[:3] / clip[3]
    u_px = (ndc[0] * 0.5 + 0.5) * w
    v_px = (0.5 - ndc[1] * 0.5) * h
    assert abs(u_px - 910.0) < 0.1
    assert abs(v_px - 480.0) < 0.1


def test_place_body_joints_aligns_shoulders_even_when_hips_offscreen():
    """Multi-joint anchoring keeps shoulders aligned to 2D video even if hips are below frame."""
    w, h, fov, depth = 1280, 720, 70.0, 1.8
    joints = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    joints[LEFT_SHOULDER] = [0.20, 0.50, 0.0]
    joints[RIGHT_SHOULDER] = [-0.20, 0.50, 0.0]
    joints[LEFT_HIP] = [0.15, 0.0, 0.0]
    joints[RIGHT_HIP] = [-0.15, 0.0, 0.0]

    p = perspective_matrix(fov, w / h, 0.1, 20.0)
    # Place shoulders cleanly in upper frame while hips fall off the bottom (y > h).
    img_px = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
    img_px[LEFT_SHOULDER] = [740.0, 260.0]
    img_px[RIGHT_SHOULDER] = [540.0, 260.0]
    img_px[LEFT_HIP] = [715.0, 760.0]  # off bottom edge!
    img_px[RIGHT_HIP] = [565.0, 760.0]

    vis = np.zeros((NUM_LANDMARKS,), dtype=np.float32)
    vis[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]] = 0.95
    state = BodyState(
        t=0.0,
        joints=joints,
        visibility=vis,
        yaw=0.0,
        facing_front=True,
        root_screen_px=(640.0, 760.0),
        depth_m=depth,
        mask=None,
        image_joints_px=img_px,
        hip_center=np.zeros(3, dtype=np.float32),
        shoulder_center=np.array([0.0, 0.50, 0.0], dtype=np.float32),
        neck=np.array([0.0, 0.55, 0.0], dtype=np.float32),
        spine=np.array([0.0, 0.25, 0.0], dtype=np.float32),
        tracking_confidence=1.0,
    )
    placed = place_body_joints_in_camera_space(state, w, h, fov)
    sh_c = 0.5 * (placed[LEFT_SHOULDER] + placed[RIGHT_SHOULDER])
    clip = p @ np.array([sh_c[0], sh_c[1], sh_c[2], 1.0], dtype=np.float32)
    ndc = clip[:3] / clip[3]
    u_px = (ndc[0] * 0.5 + 0.5) * w
    v_px = (0.5 - ndc[1] * 0.5) * h
    assert abs(u_px - 640.0) < 1.0
    assert abs(v_px - 260.0) < 1.0


def test_segment_transform_aligns_endpoints_and_handles_degenerate():
    a = np.array([0.1, -0.2, -2.0], dtype=np.float32)
    b = np.array([0.5, 0.4, -1.7], dtype=np.float32)
    m = segment_transform_matrix(a, b, radius_x_m=0.05)
    assert m is not None
    # Capsule local endpoints (0, -0.5, 0) and (0, +0.5, 0) must map to a and b.
    out_a = (m @ np.array([0.0, -0.5, 0.0, 1.0], dtype=np.float32))[:3]
    out_b = (m @ np.array([0.0, 0.5, 0.0, 1.0], dtype=np.float32))[:3]
    assert np.allclose(out_a, a, atol=1e-5)
    assert np.allclose(out_b, b, atol=1e-5)

    # Zero-length segment must return None (never NaN).
    assert segment_transform_matrix(a, a, radius_x_m=0.05) is None


def test_sphere_transform_matrix():
    m = sphere_transform_matrix(np.array([0.2, 0.5, -2.0], dtype=np.float32), 0.1)
    pt = (m @ np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32))[:3]
    assert np.allclose(pt, [0.3, 0.5, -2.0], atol=1e-5)


def test_mesh_primitives_valid_and_within_budget():
    for mesh in (build_capsule_mesh(), build_sphere_mesh()):
        assert mesh.vertices.ndim == 2 and mesh.vertices.shape[1] == 6
        assert np.all(np.isfinite(mesh.vertices))
        assert mesh.vertices.shape[0] < 1000
        normals = mesh.vertices[:, 3:6]
        norms = np.linalg.norm(normals, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)
        assert int(mesh.indices.max()) < mesh.vertices.shape[0]
    quad = build_fullscreen_quad()
    assert quad.shape == (6, 4)


def test_compute_frame_luminance():
    assert math.isclose(compute_frame_luminance(np.zeros((64, 64, 3), dtype=np.uint8)), 0.0)
    assert math.isclose(compute_frame_luminance(np.full((64, 64, 3), 255, dtype=np.uint8)), 1.0)


def test_compute_frame_light_dir_tracks_room_side():
    right_lit = np.full((128, 128, 3), 60, dtype=np.uint8)
    right_lit[:, 64:] = 220
    ld_r = compute_frame_light_dir(right_lit)
    assert math.isclose(math.sqrt(sum(c * c for c in ld_r)), 1.0, abs_tol=1e-4)
    assert ld_r[0] > 0.3

    left_lit = np.full((128, 128, 3), 60, dtype=np.uint8)
    left_lit[:, :64] = 220
    ld_l = compute_frame_light_dir(left_lit)
    assert ld_l[0] < -0.3


def test_compute_frame_ambient_rgb_prefers_person_region():
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame[:, :16] = (20, 20, 20)
    frame[:, 16:] = (80, 160, 220)
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:, 4:] = 255

    ambient = compute_frame_ambient_rgb(frame, mask)

    assert ambient[0] > ambient[2]


def test_compute_frame_black_white_levels_and_pixel_exact_arm_snap():
    lifted = np.full((128, 128, 3), 45, dtype=np.uint8)
    lifted[:, 64:] = 220
    bf, wc = compute_frame_black_white_levels(lifted)
    assert 0.05 <= bf <= 0.22 and 0.72 <= wc <= 1.0

    # Verify visible elbow & wrist snap to their exact 2D webcam pixels in camera space.
    w, h, fov = 1280, 720, 70.0
    joints = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    joints[LEFT_SHOULDER] = [0.18, 0.48, 0.0]
    joints[RIGHT_SHOULDER] = [-0.18, 0.48, 0.0]
    joints[LEFT_HIP] = [0.14, 0.0, 0.0]
    joints[RIGHT_HIP] = [-0.14, 0.0, 0.0]
    joints[LEFT_ELBOW] = [0.22, 0.20, 0.05]
    joints[LEFT_WRIST] = [0.26, -0.05, 0.08]
    img_px = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
    img_px[LEFT_SHOULDER] = [740.0, 260.0]
    img_px[RIGHT_SHOULDER] = [540.0, 260.0]
    img_px[LEFT_HIP] = [715.0, 500.0]
    img_px[RIGHT_HIP] = [565.0, 500.0]
    img_px[LEFT_ELBOW] = [840.0, 390.0]  # deliberately shifted from raw 3D world landmark
    img_px[LEFT_WRIST] = [920.0, 310.0]
    vis = np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32)
    st = BodyState(
        t=0.0,
        joints=joints,
        visibility=vis,
        yaw=0.0,
        facing_front=True,
        root_screen_px=(640.0, 500.0),
        depth_m=2.0,
        mask=None,
        image_joints_px=img_px,
        hip_center=np.zeros(3, dtype=np.float32),
        shoulder_center=np.array([0.0, 0.48, 0.0], dtype=np.float32),
        neck=np.array([0.0, 0.54, 0.0], dtype=np.float32),
        spine=np.array([0.0, 0.24, 0.0], dtype=np.float32),
        tracking_confidence=1.0,
    )
    placed = place_body_joints_in_camera_space(st, w, h, fov)
    proj = perspective_matrix(fov, w / h, 0.1, 20.0)
    for idx in (LEFT_ELBOW, LEFT_WRIST):
        clip = proj @ np.array([placed[idx, 0], placed[idx, 1], placed[idx, 2], 1.0], dtype=np.float32)
        ndc = clip[:2] / clip[3]
        px = (ndc[0] * 0.5 + 0.5) * w
        py = (0.5 - ndc[1] * 0.5) * h
        assert abs(px - img_px[idx, 0]) < 1.5
        assert abs(py - img_px[idx, 1]) < 1.5


def test_depth_only_occluder_hides_torso_behind_raised_arm():
    """End-to-end hidden OpenGL check: an arm occluder in front of the torso reveals video background."""
    w, h = 320, 240
    # Solid bright-green background BGR = (0, 255, 0).
    bg_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bg_bgr[:, :, 1] = 255

    joints = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    joints[NOSE] = [0.0, 0.65, 0.0]
    joints[LEFT_SHOULDER] = [0.20, 0.30, 0.0]
    joints[RIGHT_SHOULDER] = [-0.20, 0.30, 0.0]
    joints[LEFT_HIP] = [0.15, -0.30, 0.0]
    joints[RIGHT_HIP] = [-0.15, -0.30, 0.0]
    # Forearm cuts horizontally right across torso center (0, 0, +0.25 -> closer to camera!).
    joints[LEFT_ELBOW] = [0.25, 0.0, 0.25]
    joints[LEFT_WRIST] = [-0.25, 0.0, 0.25]

    vis = np.zeros((NUM_LANDMARKS,), dtype=np.float32)
    vis[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP, LEFT_ELBOW, LEFT_WRIST]] = 0.95
    hip_c = np.array([0.0, -0.30, 0.0], dtype=np.float32)
    sh_c = np.array([0.0, 0.30, 0.0], dtype=np.float32)
    state = BodyState(
        t=0.0,
        joints=joints,
        visibility=vis,
        yaw=0.0,
        facing_front=True,
        root_screen_px=(w * 0.5, h * 0.5),
        depth_m=2.0,
        mask=None,
        image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
        hip_center=np.zeros(3, dtype=np.float32),  # centered so (0, 0, 0) maps to screen center
        shoulder_center=sh_c,
        neck=sh_c,
        spine=0.5 * (hip_c + sh_c),
        tracking_confidence=1.0,
    )
    placed = place_body_joints_in_camera_space(state, w, h, 70.0)
    assert placed[LEFT_ELBOW, 2] > placed[LEFT_SHOULDER, 2]

    cfg = RenderConfig(
        width=w,
        height=h,
        vsync=False,
        visible=False,
        radii=CapsuleRadii(torso_x=0.18, torso_z=0.08, forearm=0.08),
    )
    renderer = ModernGLRenderer(cfg)
    try:
        renderer.occlusion_test_mode = True
        # Without occluders: center pixel shows the teal torso (blue channel > 40).
        renderer.occluders_enabled = False
        renderer.render_frame(1, bg_bgr, state, swap_buffers=False)
        no_occ_rgb = renderer.read_framebuffer_rgb()
        center_no_occ = no_occ_rgb[h // 2, w // 2]
        assert int(center_no_occ[2]) > 40  # teal torso rendered at center

        # With depth-only occluders: forearm blocks torso -> pure green background shines through!
        renderer.occluders_enabled = True
        renderer.render_frame(1, bg_bgr, state, swap_buffers=False)
        with_occ_rgb = renderer.read_framebuffer_rgb()
        center_with_occ = with_occ_rgb[h // 2, w // 2]
        assert int(center_with_occ[1]) > 240 and int(center_with_occ[2]) < 15
    finally:
        renderer.close()


def test_person_mask_clipping_and_arm_occlusion_on_tshirt():
    """Verify soft person-mask clipping removes spill AND raised arm occludes the 3D t-shirt."""
    from tryon.garments import build_bind_joints, default_body_profile, load_or_generate_garment

    w, h = 320, 240
    bg_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bg_bgr[:, :, 1] = 255  # pure green background
    profile = default_body_profile()
    t_spec, tshirt = load_or_generate_garment("tshirt", profile)
    joints = build_bind_joints(profile)
    # Raise left forearm right across the center of the chest (+Z closer to camera).
    joints[LEFT_ELBOW] = [0.22, profile.torso_length_m * 0.5, 0.26]
    joints[LEFT_WRIST] = [-0.22, profile.torso_length_m * 0.5, 0.26]

    # Person mask covers ONLY the right half of the frame (left half = background 0).
    mask = np.zeros((h // 2, w // 2), dtype=np.uint8)
    mask[:, (w // 4) :] = 255

    vis = np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32)
    state = BodyState(
        t=0.0,
        joints=joints,
        visibility=vis,
        yaw=0.0,
        facing_front=True,
        root_screen_px=(w * 0.5, h * 0.65),
        depth_m=1.6,
        mask=mask,
        image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
        hip_center=np.zeros(3, dtype=np.float32),
        shoulder_center=np.array([0.0, profile.torso_length_m, 0.0], dtype=np.float32),
        neck=np.array([0.0, profile.torso_length_m + 0.05, 0.0], dtype=np.float32),
        spine=np.array([0.0, profile.torso_length_m * 0.5, 0.0], dtype=np.float32),
        tracking_confidence=1.0,
    )

    renderer = ModernGLRenderer(
        RenderConfig(width=w, height=h, vsync=False, visible=False, mask_clipping=True)
    )
    try:
        renderer.set_garments([(tshirt, (0.15, 0.25, 0.90))], profile)
        renderer.view_mode = "garments"
        renderer.occluders_enabled = True
        renderer.render_frame(1, bg_bgr, state, swap_buffers=False)
        rgb = renderer.read_framebuffer_rgb()

        # Left side (outside person mask) must stay pure green (blue channel near 0).
        left_blue_max = int(rgb[:, : (w // 2) - 10, 2].max())
        assert left_blue_max < 25, f"Garment spilled outside person mask (blue={left_blue_max})"

        # Right side chest where raised forearm crosses must also show green background (occluded!).
        chest_y = int(h * 0.48)
        right_chest_arm = rgb[chest_y, (w // 2) + 12]
        assert int(right_chest_arm[1]) > 220 and int(right_chest_arm[2]) < 30
    finally:
        renderer.close()
