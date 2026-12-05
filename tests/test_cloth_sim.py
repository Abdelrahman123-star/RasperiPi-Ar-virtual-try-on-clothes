from __future__ import annotations

import math
import time

import numpy as np

from tryon.body import (
    LEFT_ELBOW,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyState,
)
from tryon.garments import build_bind_joints, default_body_profile, load_or_generate_garment
from tryon.garments.cloth_sim import CLOTH_RINGS, CLOTH_SEGS, ClothProxySim, compute_arm_bend_factors
from tryon.pose import NUM_LANDMARKS
from tryon.render.renderer import ModernGLRenderer, RenderConfig


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def test_cloth_proxy_sim_pinned_chest_twist_stability_and_speed():
    profile = default_body_profile()
    base_j = build_bind_joints(profile)
    sim = ClothProxySim()

    # Step 1 initializes rest state.
    d0 = sim.step(base_j, 0.0)
    assert d0.shape == (CLOTH_RINGS, CLOTH_SEGS, 3)
    assert np.allclose(d0, 0.0)

    # Step 2: sudden sideways move + spin -> hem reacts, chest stays pinned, bounded <= 4.5 cm.
    moved = (base_j @ _rot_y(22.0).T + np.array([0.08, 0.0, 0.0], dtype=np.float32)).astype(np.float32)
    d1 = sim.step(moved, 0.033)
    assert np.all(np.isfinite(d1))
    assert float(np.max(np.abs(d1))) <= 0.045 + 1e-6
    # Upper chest/shoulders (rings 5..7) must stay strictly pinned at 0.
    assert np.allclose(d1[5:], 0.0)
    # Bottom hem (ring 0) must visibly react.
    d1_max = float(np.max(np.abs(d1[0])))
    assert d1_max > 0.005

    # Settles smoothly toward rest when standing still; fast enough for Pi 5 (< 2 ms/step).
    t0 = time.perf_counter()
    t = 0.033
    for _ in range(40):
        t += 0.033
        d_end = sim.step(moved, t)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 40.0
    assert elapsed_ms < 2.0
    assert float(np.max(np.abs(d_end[0]))) < d1_max * 0.25


def test_compute_arm_bend_factors_straight_vs_bent():
    profile = default_body_profile()
    j = build_bind_joints(profile, arm_angle_deg=15.0)
    vis = np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32)
    l_bend, r_bend, l_pit, r_pit = compute_arm_bend_factors(j, vis)
    assert l_bend < 0.1 and r_bend < 0.1
    assert l_pit > 0.7 and r_pit > 0.7

    # Bend left elbow 90 deg forward and raise right arm out horizontally.
    j[LEFT_WRIST] = j[LEFT_ELBOW] + np.array([0.0, 0.0, 0.24], dtype=np.float32)
    j[RIGHT_ELBOW] = j[RIGHT_SHOULDER] + np.array([-0.26, 0.0, 0.0], dtype=np.float32)
    j[RIGHT_WRIST] = j[RIGHT_ELBOW] + np.array([-0.22, 0.0, 0.0], dtype=np.float32)
    l_bend2, r_bend2, _, r_pit2 = compute_arm_bend_factors(j, vis)
    assert l_bend2 > 0.55
    assert r_bend2 < 0.15
    assert r_pit2 < 0.25


def test_offscreen_gl_renders_cloth_sim_ibl_and_contact_shadows():
    w, h = 480, 360
    bg = np.full((h, w, 3), 230, dtype=np.uint8)
    profile = default_body_profile()
    ls_spec, ls_mesh = load_or_generate_garment("longsleeve", profile)
    bind_joints = build_bind_joints(profile)

    renderer = ModernGLRenderer(RenderConfig(width=w, height=h, vsync=False, visible=False))
    try:
        renderer.set_garments([(ls_mesh, ls_spec.default_color)], profile)
        renderer.view_mode = "garments"
        for fid, shift_x in enumerate((0.0, 0.04, 0.08), start=1):
            j = bind_joints.copy()
            j[:, 0] += shift_x
            state = BodyState(
                t=float(fid) * 0.033,
                joints=j,
                visibility=np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32),
                yaw=0.0,
                facing_front=True,
                root_screen_px=(w * 0.5, h * 0.54),
                depth_m=2.0,
                mask=None,
                image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
                hip_center=np.array([shift_x, 0.0, 0.0], dtype=np.float32),
                shoulder_center=np.array([shift_x, profile.torso_length_m, 0.0], dtype=np.float32),
                neck=np.array([shift_x, profile.torso_length_m + 0.05, 0.0], dtype=np.float32),
                spine=np.array([shift_x, profile.torso_length_m * 0.5, 0.0], dtype=np.float32),
                tracking_confidence=1.0,
            )
            renderer.render_frame(fid, bg, state, swap_buffers=False)
            rgb = renderer.read_framebuffer_rgb()
            non_bg = np.any(np.abs(rgb.astype(np.int16) - 230) > 15, axis=2)
            assert int(np.sum(non_bg)) > 1500
    finally:
        renderer.close()
