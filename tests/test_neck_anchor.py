"""Upper garments start at the shoulders / base of the neck, never on the chin or face."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tryon.body import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from tryon.garments.skeleton import BONE_SPINE, GarmentRig, build_bind_joints, default_body_profile
from tryon.reconstruct.geometry import cap_neck_rise
from tryon.reconstruct.tshirt import (
    NECK_CEILING_ABOVE_JOINT_M,
    SHOULDER_EASE_M,
    SHOULDER_SEAM_ABOVE_JOINT_M,
    _raise_shoulders,
)

NUM_LANDMARKS = 33  # MediaPipe pose landmarks


def test_cap_neck_rise_squeezes_tall_collars_only_above_the_seam() -> None:
    prof = default_body_profile()
    seam = prof.torso_length_m + SHOULDER_SEAM_ABOVE_JOINT_M
    ys = np.array([0.1, seam - 0.05, seam, seam + 0.05, prof.torso_length_m + 0.16])
    pos = np.stack([np.zeros_like(ys), ys, np.zeros_like(ys)], axis=1)
    cap_neck_rise(pos, prof)
    assert pos[:, 1].max() <= prof.torso_length_m + NECK_CEILING_ABOVE_JOINT_M + 1e-9
    np.testing.assert_allclose(pos[:3, 1], ys[:3])  # body below the seam is untouched
    assert np.all(np.diff(pos[:, 1]) > 0)  # order kept: no folding


def test_cap_neck_rise_leaves_low_necklines_alone() -> None:
    prof = default_body_profile()
    pos = np.array([[0.0, prof.torso_length_m + 0.04, 0.0], [0.0, 0.2, 0.0]])
    before = pos.copy()
    cap_neck_rise(pos, prof)
    np.testing.assert_array_equal(pos, before)


def _live_joints(rig: GarmentRig, torso_stretch: float) -> np.ndarray:
    """Bind joints moved 1 m back, with the hips pushed `torso_stretch` x further below the shoulders."""
    j = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    j[: rig.bind_joints.shape[0]] = rig.bind_joints
    sh_c = 0.5 * (j[LEFT_SHOULDER] + j[RIGHT_SHOULDER])
    for h in (LEFT_HIP, RIGHT_HIP):
        j[h] = sh_c + (j[h] - sh_c) * torso_stretch
    return j + np.array([0.0, 0.0, -1.0], dtype=np.float32)


def _skin(rig: GarmentRig, joints: np.ndarray, vis: np.ndarray | None, p_bind: np.ndarray) -> np.ndarray:
    m = rig.compute_skin_matrices(joints, visibility=vis)[BONE_SPINE]
    return (m @ np.append(p_bind, 1.0))[:3]


def test_shoulder_seam_stays_on_live_shoulders_when_torso_stretch_is_clamped() -> None:
    prof = default_body_profile()
    rig = GarmentRig(prof)
    seam_bind = np.array([0.0, prof.torso_length_m + SHOULDER_SEAM_ABOVE_JOINT_M, 0.0])
    live = _live_joints(rig, torso_stretch=1.8)  # beyond the 1.38 stretch clamp
    sh_c = 0.5 * (live[LEFT_SHOULDER] + live[RIGHT_SHOULDER])
    got = _skin(rig, live, None, seam_bind)
    assert abs(float(got[1] - sh_c[1]) - SHOULDER_SEAM_ABOVE_JOINT_M) < 0.02


def test_guessed_hips_do_not_stretch_the_collar_above_the_shoulders() -> None:
    prof = default_body_profile()
    rig = GarmentRig(prof)
    collar_bind = np.array([0.0, prof.torso_length_m + NECK_CEILING_ABOVE_JOINT_M, 0.0])
    live = _live_joints(rig, torso_stretch=1.3)
    sh_c = 0.5 * (live[LEFT_SHOULDER] + live[RIGHT_SHOULDER])
    vis = np.ones(NUM_LANDMARKS, dtype=np.float32)
    vis[[LEFT_HIP, RIGHT_HIP]] = 0.1  # hips below the bottom edge of a laptop webcam
    got = _skin(rig, live, vis, collar_bind)
    np.testing.assert_allclose(got[1] - sh_c[1], NECK_CEILING_ABOVE_JOINT_M, atol=1e-4)


def test_neck_ceiling_moves_up_with_measured_shoulders() -> None:
    prof = replace(default_body_profile(), shoulder_rise_m=0.066)
    top = prof.torso_length_m + 0.11
    pos = np.array([[0.0, top, 0.0], [0.0, 0.2, 0.0]])
    cap_neck_rise(pos, prof)
    np.testing.assert_allclose(pos[0, 1], top)  # base of the neck: not flattened to the fixed ceiling


def test_each_shoulder_of_a_tilted_shirt_is_lifted_to_the_measured_height() -> None:
    prof = replace(default_body_profile(), shoulder_rise_m=0.066)
    joints = build_bind_joints(prof, arm_angle_deg=17.5)
    jx, jy = abs(float(joints[LEFT_SHOULDER, 0])), float(joints[LEFT_SHOULDER, 1])
    pos = np.array([[-jx, jy + 0.045, 0.0], [jx, jy + 0.015, 0.0]])
    _raise_shoulders(pos, np.zeros(2), np.zeros(2), prof, joints)
    np.testing.assert_allclose(pos[:, 1], jy + 0.066 + SHOULDER_EASE_M, atol=1e-6)
