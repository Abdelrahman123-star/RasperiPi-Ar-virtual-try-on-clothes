"""Sleeves must not spin or jump from small tracking changes; impossible bodies are refused."""

import json
import math

import numpy as np
from PIL import Image

from fixtures.synthetic_tshirt import render_pair
from tryon.body import LEFT_ELBOW, LEFT_SHOULDER, LEFT_WRIST, BodyProfile, profile_from_samples
from tryon.garments import default_body_profile
from tryon.garments.halo_loader import load_halo_garment
from tryon.garments.skeleton import (
    BONE_L_FOREARM,
    BONE_L_UPPER_ARM,
    BONE_R_UPPER_ARM,
    GarmentRig,
    build_bind_joints,
)
from tryon.reconstruct.pipeline import reconstruct_tshirt

PROFILE = default_body_profile()
# seen live on 2026-12-10: calibrating with the body partly out of view
BAD = dict(
    shoulder_width_m=0.28,
    hip_width_m=0.23,
    torso_length_m=1.63,
    upper_arm_m=0.57,
    forearm_m=0.18,
    thigh_m=1.22,
    shin_m=0.31,
)


def _arm(upper, fore, vis=0.95):
    joints = build_bind_joints(PROFILE)
    u = np.array(upper, np.float32) / np.linalg.norm(upper)
    f = np.array(fore, np.float32) / np.linalg.norm(fore)
    joints[LEFT_ELBOW] = joints[LEFT_SHOULDER] + PROFILE.upper_arm_m * u
    joints[LEFT_WRIST] = joints[LEFT_ELBOW] + PROFILE.forearm_m * f
    visibility = np.full(len(joints), 0.95, np.float32)
    visibility[LEFT_ELBOW] = visibility[LEFT_WRIST] = vis
    return joints, visibility


def _turn(a, b):
    """Angle between two skin matrices' rotations, degrees."""
    ra, rb = (np.linalg.qr(m[:3, :3])[0] * np.sign(np.diag(np.linalg.qr(m[:3, :3])[1])) for m in (a, b))
    return math.degrees(math.acos(float(np.clip((np.trace(ra @ rb.T) - 1.0) / 2.0, -1.0, 1.0))))


def test_bind_pose_is_unchanged():
    skin = GarmentRig(PROFILE).compute_skin_matrices(build_bind_joints(PROFILE))
    assert np.allclose(skin, np.eye(4), atol=1e-4)


def test_arm_toward_the_camera_does_not_spin_the_sleeve():
    rig, rng = GarmentRig(PROFILE), np.random.default_rng(0)
    for direction in ((0, 0, 1), (0.1, -0.2, 1), (0.1, -0.7, 0.7), (0.2, 1, 0), (0.25, -1, 0)):
        prev, worst = None, 0.0
        for _ in range(200):
            d = np.array(direction, np.float32) / np.linalg.norm(direction) + rng.normal(0, 0.035, 3)
            skin = rig.compute_skin_matrices(*_arm(d, d))
            if prev is not None:
                worst = max(worst, _turn(skin[BONE_L_UPPER_ARM], prev[BONE_L_UPPER_ARM]))
                worst = max(worst, _turn(skin[BONE_L_FOREARM], prev[BONE_L_FOREARM]))
            prev = skin
        assert worst < 25.0, (direction, worst)


def test_elbow_confidence_fades_instead_of_jumping():
    rig = GarmentRig(PROFILE)
    for direction in ((1, 0, 0), (0.1, 1, 0), (0, 0, 1)):
        prev = None
        for vis in np.arange(0.20, 0.72, 0.02):
            skin = rig.compute_skin_matrices(*_arm(direction, direction, float(vis)))[BONE_L_UPPER_ARM]
            if prev is not None:
                assert _turn(skin, prev) < 20.0, (direction, vis, _turn(skin, prev))
            prev = skin


def test_impossible_saved_profile_is_ignored(tmp_path):
    path = tmp_path / "body_profile.json"
    path.write_text(json.dumps(BAD))
    assert BodyProfile.load(path) is None
    PROFILE.save(path)
    assert BodyProfile.load(path) == PROFILE


def test_calibration_estimates_impossible_lengths():
    profile, measured, estimated = profile_from_samples([dict(BAD)] * 30)
    assert profile.torso_length_m < 0.70 and profile.thigh_m < 0.60 and profile.upper_arm_m < 0.42
    assert "torso_length" not in measured and any("torso_length" in e for e in estimated)


def test_short_sleeves_are_tubes_that_follow_the_arm(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    for name, rgb in zip(("front.png", "back.png"), render_pair(), strict=True):
        Image.fromarray(rgb).save(inp / name)
    res = reconstruct_tshirt(inp, item_id="t", out_root=tmp_path / "w", preview=False)
    mesh, _ = load_halo_garment(res.out_dir, PROFILE)
    arm = np.isin(mesh.bone_ids, (BONE_L_UPPER_ARM, BONE_R_UPPER_ARM))
    share = (mesh.bone_weights * arm).sum(axis=1)
    assert share.max() > 0.99  # the cuff turns with the arm (partly, on a real person, it stayed behind)
    bind = build_bind_joints(PROFILE, mesh.bind_arm_angle_deg)
    axis = bind[LEFT_ELBOW] - bind[LEFT_SHOULDER]
    axis /= np.linalg.norm(axis)
    rel = mesh.positions - bind[LEFT_SHOULDER]
    along = rel @ axis
    cuff = (share > 0.9) & (rel[:, 0] * axis[0] > 0) & (along > 0.08)
    radius = np.linalg.norm(rel[cuff] - along[cuff, None] * axis, axis=1)
    assert cuff.sum() > 50 and 0.05 < np.median(radius) < 0.08  # a tube on the arm, not a flare
