"""Gravity and fabric stiffness: sleeves sag when held out, rigid fabric and hanging arms do not."""

from dataclasses import replace

import numpy as np
import pytest

from tryon.garments import GarmentSpec, default_body_profile, generate_garment
from tryon.garments.mesh import fabric_softness
from tryon.garments.skeleton import sleeve_end_fraction
from tryon.reconstruct.preview import body_state
from tryon.render import garment_pass
from tryon.render.camera_math import place_body_joints_in_camera_space
from tryon.render.garment_pass import hang_directions


def test_jeans_are_stiffer_than_a_tshirt():
    assert fabric_softness("pants") < 0.5 * fabric_softness("tshirt")


def test_directions_follow_the_pose_and_ignore_hidden_joints():
    state = body_state(default_body_profile(), 0.0, arm_deg=90.0)
    joints = place_body_joints_in_camera_space(state, 640, 480, 62.0)
    left, right, up = hang_directions(joints, state.visibility)
    assert abs(left[1]) < 0.1 and abs(right[1]) < 0.1 and up[1] > 0.99  # T-pose, upright
    hidden = state.visibility.copy()
    hidden[:] = 0.1
    assert hang_directions(joints, hidden) == [(0.0, -1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 1.0, 0.0)]


def _render(renderer, profile, arm_deg: float, frames_from: int) -> np.ndarray:
    state = body_state(profile, 0.0, depth_m=1.9, arm_deg=arm_deg)
    background = np.full((480, 640, 3), 120, np.uint8)
    for n in range(frames_from, frames_from + 3):
        renderer.render_frame(n, background, replace(state, t=n / 30.0), swap_buffers=False)
    image = renderer.read_framebuffer_rgb().astype(int)
    return np.abs(image - 120).max(axis=2) > 12


def test_sleeves_sag_only_when_the_arm_is_held_out(monkeypatch: pytest.MonkeyPatch):
    from tryon.render.renderer import ModernGLRenderer, RenderConfig

    profile = default_body_profile()
    try:
        renderer = ModernGLRenderer(
            RenderConfig(width=640, height=480, vsync=False, visible=False, fov_horizontal_deg=62)
        )
    except Exception as exc:  # no OpenGL on this machine
        pytest.skip(f"no OpenGL: {exc}")
    try:
        renderer.occluders_enabled = False
        mesh = generate_garment(GarmentSpec(name="tee", garment_type="tshirt"), profile)
        renderer.set_garments([(mesh, (0.8, 0.1, 0.1))], profile)
        shapes = {}
        for softness in (0.0, 1.0):
            monkeypatch.setattr(garment_pass, "fabric_softness", lambda _type, s=softness: s)
            shapes[softness] = [_render(renderer, profile, a, 10 * int(a)) for a in (4.0, 85.0)]
        hanging = (shapes[0.0][0] ^ shapes[1.0][0]).sum()
        held_out = (shapes[0.0][1] ^ shapes[1.0][1]).sum()
        assert held_out > 150 and hanging < 0.3 * held_out
    finally:
        renderer.close()


def test_sleeve_end_is_read_from_the_garment():
    profile = default_body_profile()
    mesh = generate_garment(GarmentSpec(name="tee", garment_type="tshirt"), profile)
    end = sleeve_end_fraction(
        mesh.positions, mesh.bone_ids, mesh.bone_weights, profile, mesh.bind_arm_angle_deg
    )
    assert 0.2 < end < 1.2
    pants = generate_garment(GarmentSpec(name="legs", garment_type="pants"), profile)
    assert sleeve_end_fraction(pants.positions, pants.bone_ids, pants.bone_weights, profile, 17.5) == 0.0


def test_a_top_is_always_drawn_over_the_bottoms():
    from tryon.render.renderer import ModernGLRenderer, RenderConfig

    profile = default_body_profile()
    try:
        renderer = ModernGLRenderer(
            RenderConfig(width=640, height=480, vsync=False, visible=False, fov_horizontal_deg=62)
        )
    except Exception as exc:  # no OpenGL on this machine
        pytest.skip(f"no OpenGL: {exc}")
    try:
        renderer.occluders_enabled = False
        tee = generate_garment(GarmentSpec(name="tee", garment_type="tshirt"), profile)
        legs = generate_garment(GarmentSpec(name="legs", garment_type="pants"), profile)
        deep = legs.positions.copy()
        deep[:, 2] *= 1.35  # jeans deeper than the shirt: they used to poke through it
        legs = replace(legs, positions=deep)
        red, blue = (0.8, 0.1, 0.1), (0.1, 0.1, 0.8)
        state = body_state(profile, 0.0, depth_m=1.9)
        shots = []
        for outfit in ([(tee, red)], [(tee, red), (legs, blue)]):
            renderer.set_garments(outfit, profile)
            renderer.reset_motion()
            renderer.render_frame(1, np.full((480, 640, 3), 120, np.uint8), state, swap_buffers=False)
            shots.append(renderer.read_framebuffer_rgb().astype(int))
        shirt = (shots[0][:, :, 0] - shots[0][:, :, 2]) > 40
        blue_through = shirt & ((shots[1][:, :, 2] - shots[1][:, :, 0]) > 40)
        assert shirt.sum() > 2000 and blue_through.sum() < 0.01 * shirt.sum()
    finally:
        renderer.close()
