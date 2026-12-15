from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tryon.body import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_EYE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_EYE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyCalibrator,
    BodyMeasurements,
    BodyModel,
    BodyProfile,
    BodyShape,
    BodyState,
    blend_body_states,
    compute_focal_px,
    compute_raw_yaw,
    estimate_body_measurements,
    estimate_body_shape,
    estimate_depth_m,
    mp_world_to_project,
    predict_body_state,
    profile_from_samples,
    unwrap_angle,
)
from tryon.pose import NUM_LANDMARKS, PoseResult


def _rot_y(theta_rad: float) -> np.ndarray:
    """Right-handed rotation matrix about +Y (project convention)."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _synthetic_pose(
    yaw_rad: float = 0.0,
    depth_m: float = 2.0,
    shoulder_width_m: float = 0.40,
    hip_width_m: float = 0.30,
    torso_m: float = 0.50,
    face_vis: float = 0.95,
    timestamp_ms: int = 0,
    fov_deg: float = 70.0,
    width_px: int = 1280,
    height_px: int = 720,
) -> PoseResult:
    """Build a synthetic PoseResult in raw MediaPipe coordinates for a person at `yaw_rad` and `depth_m`."""
    # Define skeleton in project coords (+X screen right, +Y up, +Z toward camera) at yaw=0.
    # Mirror space facing camera: RIGHT_SHOULDER (12) is on screen-left (-X), LEFT_SHOULDER (11) on +X.
    proj = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    half_sh = shoulder_width_m * 0.5
    half_hip = hip_width_m * 0.5
    proj[NOSE] = [0.0, torso_m + 0.18, 0.08]
    proj[LEFT_EYE] = [0.03, torso_m + 0.21, 0.06]
    proj[RIGHT_EYE] = [-0.03, torso_m + 0.21, 0.06]
    proj[LEFT_SHOULDER] = [half_sh, torso_m, 0.0]
    proj[RIGHT_SHOULDER] = [-half_sh, torso_m, 0.0]
    proj[LEFT_ELBOW] = [half_sh + 0.08, torso_m - 0.30, 0.0]
    proj[RIGHT_ELBOW] = [-half_sh - 0.08, torso_m - 0.30, 0.0]
    proj[LEFT_WRIST] = [half_sh + 0.12, torso_m - 0.56, 0.0]
    proj[RIGHT_WRIST] = [-half_sh - 0.12, torso_m - 0.56, 0.0]
    proj[LEFT_HIP] = [half_hip, 0.0, 0.0]
    proj[RIGHT_HIP] = [-half_hip, 0.0, 0.0]
    proj[LEFT_KNEE] = [half_hip, -0.45, 0.0]
    proj[RIGHT_KNEE] = [-half_hip, -0.45, 0.0]
    proj[LEFT_ANKLE] = [half_hip, -0.88, 0.0]
    proj[RIGHT_ANKLE] = [-half_hip, -0.88, 0.0]

    rotated = (proj @ _rot_y(yaw_rad).T).astype(np.float32)

    # Convert project coords back to raw MediaPipe world coords (flip Y and Z).
    mp_world = rotated.copy()
    mp_world[:, 1] = -mp_world[:, 1]
    mp_world[:, 2] = -mp_world[:, 2]

    # Project to normalized MediaPipe image coords (x right [0..1], y down [0..1]).
    focal_px = compute_focal_px(width_px, fov_deg)
    img = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    for i in range(NUM_LANDMARKS):
        z_cam = max(depth_m - rotated[i, 2], 0.2)
        u_px = width_px * 0.5 + focal_px * (rotated[i, 0] / z_cam)
        v_px = height_px * 0.5 - focal_px * (rotated[i, 1] / z_cam)
        img[i, 0] = u_px / width_px
        img[i, 1] = v_px / height_px
        img[i, 2] = mp_world[i, 2]

    vis = np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32)
    vis[[NOSE, LEFT_EYE, RIGHT_EYE]] = face_vis
    return PoseResult(
        timestamp_ms=timestamp_ms, image_landmarks=img, world_landmarks=mp_world, visibility=vis
    )


def test_mp_world_to_project_flips_y_and_z_preserving_handedness():
    raw = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    proj = mp_world_to_project(raw)
    assert np.allclose(proj, np.eye(3, dtype=np.float32))
    assert np.isclose(np.linalg.det(proj), 1.0)


def test_raw_yaw_signs_match_convention():
    for deg in (-90.0, -45.0, 0.0, 45.0, 90.0):
        pose = _synthetic_pose(yaw_rad=math.radians(deg))
        joints = mp_world_to_project(pose.world_landmarks)
        yaw = compute_raw_yaw(joints, pose.visibility)
        assert abs(math.degrees(yaw) - deg) < 1e-3


def test_unwrap_angle_crosses_pi_smoothly():
    ref = math.radians(175.0)
    unwrapped = unwrap_angle(math.radians(-175.0), ref)
    assert math.isclose(math.degrees(unwrapped), 185.0, abs_tol=1e-4)


def test_body_model_tracks_90_degree_turn_without_flips():
    model = BodyModel(fov_horizontal_deg=70.0, min_cutoff=1.5, beta=0.2)
    # 0 -> +90 deg -> -90 deg -> 0 over 180 frames at 30 FPS.
    angles_deg = np.concatenate([np.linspace(0, 90, 60), np.linspace(90, -90, 80), np.linspace(-90, 0, 40)])
    yaws_deg: list[float] = []
    for i, deg in enumerate(angles_deg):
        t_s = i / 30.0
        pose = _synthetic_pose(yaw_rad=math.radians(float(deg)), timestamp_ms=int(t_s * 1000))
        state = model.update(pose, 1280, 720, t_s)
        assert state is not None
        yaws_deg.append(math.degrees(state.yaw))

    deltas = [abs(yaws_deg[i] - yaws_deg[i - 1]) for i in range(1, len(yaws_deg))]
    flips = sum(1 for d in deltas if d > 25.0)
    stable_pct = 100.0 * (1.0 - flips / len(deltas))
    assert stable_pct >= 99.0
    assert max(yaws_deg) > 80.0
    assert min(yaws_deg) < -80.0


def test_facing_hysteresis_prevents_flicker():
    model = BodyModel(facing_enter_vis=0.6, facing_exit_vis=0.4)
    # Starts facing front; visibility at 0.5 stays front.
    s1 = model.update(_synthetic_pose(face_vis=0.5), 1280, 720, 0.0)
    assert s1 is not None and s1.facing_front is True
    # Drop below 0.4 -> switches to back.
    s2 = model.update(_synthetic_pose(face_vis=0.3), 1280, 720, 0.033)
    assert s2 is not None and s2.facing_front is False
    # Rise to 0.5 -> stays back (hysteresis).
    s3 = model.update(_synthetic_pose(face_vis=0.5), 1280, 720, 0.066)
    assert s3 is not None and s3.facing_front is False
    # Rise above 0.6 -> switches back to front.
    s4 = model.update(_synthetic_pose(face_vis=0.7), 1280, 720, 0.100)
    assert s4 is not None and s4.facing_front is True


def test_depth_estimation_accuracy_front_and_turned():
    focal = compute_focal_px(1280, 70.0)
    sh_px_front = focal * 0.40 / 2.2
    z_front = estimate_depth_m(sh_px_front, 0.40, focal, yaw_rad=0.0)
    assert math.isclose(z_front, 2.2, rel_tol=1e-3)

    yaw = math.radians(45.0)
    sh_px_turned = focal * (0.40 * math.cos(yaw)) / 2.2
    z_turned = estimate_depth_m(sh_px_turned, 0.40, focal, yaw_rad=yaw)
    assert math.isclose(z_turned, 2.2, rel_tol=1e-3)


def test_calibration_computes_median_and_persists(tmp_path: Path):
    model = BodyModel()
    cal = BodyCalibrator(duration_s=1.0, min_samples=10, min_visibility=0.6, max_yaw_deg=20.0)
    cal.start(0.0)
    profile = None
    for i in range(40):
        t_s = i / 30.0
        pose = _synthetic_pose(yaw_rad=0.0, shoulder_width_m=0.42, hip_width_m=0.32, torso_m=0.52)
        state = model.update(pose, 1280, 720, t_s)
        assert state is not None
        out = cal.update(state)
        if out is not None:
            profile = out
            break

    assert profile is not None
    assert math.isclose(profile.shoulder_width_m, 0.42, abs_tol=0.02)
    assert math.isclose(profile.hip_width_m, 0.32, abs_tol=0.02)
    assert math.isclose(profile.torso_length_m, 0.52, abs_tol=0.02)

    path = tmp_path / "body_profile.json"
    profile.save(path)
    loaded = BodyProfile.load(path)
    assert loaded == profile


def test_loss_of_tracking_holds_then_fades():
    model = BodyModel(hold_timeout_s=0.3, fade_duration_s=0.3)
    s0 = model.update(_synthetic_pose(), 1280, 720, 0.0)
    assert s0 is not None and s0.tracking_confidence == 1.0

    # Within hold window: confidence remains 1.0.
    s_hold = model.update(None, 1280, 720, 0.20)
    assert s_hold is not None and s_hold.tracking_confidence == 1.0

    # Halfway through fade window: confidence ~ 0.5.
    s_fade = model.update(None, 1280, 720, 0.45)
    assert s_fade is not None and math.isclose(s_fade.tracking_confidence, 0.5, abs_tol=0.05)

    # Past hold + fade: returns None.
    assert model.update(None, 1280, 720, 0.65) is None


def test_depth_stays_stable_during_full_90_degree_turn():
    """Regression test: turning 0 -> 90 deg must NOT spike depth_m (shrinking the 3D body)."""
    model = BodyModel(fov_horizontal_deg=70.0, min_cutoff=1.5, beta=0.2)
    depths: list[float] = []
    for i, deg in enumerate(np.linspace(0.0, 90.0, 60)):
        t_s = i / 30.0
        pose = _synthetic_pose(yaw_rad=math.radians(float(deg)), depth_m=2.0, timestamp_ms=int(t_s * 1000))
        state = model.update(pose, 1280, 720, t_s)
        assert state is not None
        depths.append(state.depth_m)
    assert min(depths) > 1.7, f"Depth collapsed to {min(depths):.2f} m during 90 deg turn"
    assert max(depths) < 2.3, f"Depth spiked to {max(depths):.2f} m during 90 deg turn (body shrinks!)"


def test_predict_body_state_extrapolates_and_clamps():
    model = BodyModel(min_cutoff=5.0, beta=1.0)
    s0 = model.update(_synthetic_pose(yaw_rad=0.0, timestamp_ms=0), 1280, 720, 0.0)
    s1 = model.update(_synthetic_pose(yaw_rad=math.radians(10.0), timestamp_ms=33), 1280, 720, 0.033)
    assert s0 is not None and s1 is not None
    pred = predict_body_state(s0, s1, target_t_s=0.066, max_lead_s=0.045)
    assert pred is not None
    assert pred.yaw > s1.yaw
    # Far future target must clamp lead to max_lead_s (0.045 s).
    pred_far = predict_body_state(s0, s1, target_t_s=1.0, max_lead_s=0.045)
    assert pred_far is not None
    assert math.isclose(pred_far.t, s1.t + 0.045, abs_tol=1e-5)


def test_facing_yaw_hysteresis_switches_to_back_without_flicker():
    """Even if MediaPipe keeps face_vis high, turning past 105 deg switches cleanly to BACK."""
    model = BodyModel(
        min_cutoff=5.0,
        beta=2.0,
        max_yaw_rate_rad_s=20.0,
        facing_back_yaw_deg=105.0,
        facing_front_yaw_deg=80.0,
    )
    # Turn smoothly 0 -> 130 deg (even with face_vis=0.95) -> switches to BACK.
    last = None
    for i, deg in enumerate(np.linspace(0.0, 130.0, 30)):
        last = model.update(
            _synthetic_pose(yaw_rad=math.radians(float(deg)), face_vis=0.95), 1280, 720, i / 30.0
        )
    assert last is not None and last.facing_front is False

    # Turn back slightly to 90 deg -> hysteresis keeps BACK (must drop below 80 deg).
    for i, deg in enumerate(np.linspace(130.0, 90.0, 15), start=30):
        last = model.update(
            _synthetic_pose(yaw_rad=math.radians(float(deg)), face_vis=0.95), 1280, 720, i / 30.0
        )
    assert last is not None and last.facing_front is False

    # Turn back to 40 deg -> cleanly returns to FRONT.
    for i, deg in enumerate(np.linspace(90.0, 40.0, 20), start=45):
        last = model.update(
            _synthetic_pose(yaw_rad=math.radians(float(deg)), face_vis=0.95), 1280, 720, i / 30.0
        )
    assert last is not None and last.facing_front is True


def test_loss_of_tracking_fades_in_smoothly_on_reacquire():
    model = BodyModel(hold_timeout_s=0.2, fade_duration_s=0.2, fade_in_duration_s=0.2)
    s0 = model.update(_synthetic_pose(), 1280, 720, 0.0)
    assert s0 is not None and s0.tracking_confidence == 1.0
    # Lose tracking past hold + fade-out -> returns None.
    assert model.update(None, 1280, 720, 0.5) is None
    # Re-acquire at t=0.6 -> starts low and ramps smoothly to 1.0 by t=0.8.
    r0 = model.update(_synthetic_pose(), 1280, 720, 0.6)
    r_mid = model.update(_synthetic_pose(), 1280, 720, 0.7)
    r_full = model.update(_synthetic_pose(), 1280, 720, 0.85)
    assert r0 is not None and r0.tracking_confidence < 0.2
    assert r_mid is not None and 0.4 < r_mid.tracking_confidence < 0.7
    assert r_full is not None and r_full.tracking_confidence == 1.0


def test_blend_body_states_glides_smoothly():
    model = BodyModel(min_cutoff=5.0, beta=1.0)
    s0 = model.update(_synthetic_pose(yaw_rad=0.0, timestamp_ms=0), 1280, 720, 0.0)
    s1 = model.update(_synthetic_pose(yaw_rad=math.radians(20.0), timestamp_ms=33), 1280, 720, 0.033)
    assert s0 is not None and s1 is not None
    mid = blend_body_states(s0, s1, alpha=0.5)
    assert mid is not None
    assert s0.yaw < mid.yaw < s1.yaw
    assert blend_body_states(None, s1, alpha=0.5) is s1
    assert blend_body_states(s0, None, alpha=0.5) is None


def test_estimate_body_shape_uses_person_mask_and_has_bounded_scales():
    profile = BodyProfile(0.40, 0.30, 0.55, 0.30, 0.25, 0.40, 0.40)
    joints = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    joints[LEFT_SHOULDER] = [0.20, 0.55, 0.0]
    joints[RIGHT_SHOULDER] = [-0.20, 0.55, 0.0]
    joints[LEFT_HIP] = [0.15, 0.0, 0.0]
    joints[RIGHT_HIP] = [-0.15, 0.0, 0.0]
    image_px = np.zeros((NUM_LANDMARKS, 2), dtype=np.float32)
    image_px[LEFT_SHOULDER] = [760.0, 220.0]
    image_px[RIGHT_SHOULDER] = [520.0, 220.0]
    image_px[LEFT_HIP] = [700.0, 520.0]
    image_px[RIGHT_HIP] = [580.0, 520.0]
    mask = np.zeros((120, 200), dtype=np.uint8)
    mask[36:90, 45:155] = 255

    shape = estimate_body_shape(joints, image_px, mask, 2.0, 1280, 720, 914.0, profile)

    assert isinstance(shape, BodyShape)
    assert shape.confidence == 0.85
    assert 0.75 <= shape.chest_scale <= 1.35
    assert 0.75 <= shape.waist_scale <= 1.35
    assert 0.75 <= shape.hip_scale <= 1.35


def test_body_measurements_are_confidence_weighted_and_plausible():
    profile = BodyProfile(0.40, 0.30, 0.55, 0.30, 0.25, 0.40, 0.40)
    pose = _synthetic_pose(shoulder_width_m=0.46, hip_width_m=0.34)
    joints = mp_world_to_project(pose.world_landmarks)
    measurements = estimate_body_measurements(joints, pose.visibility, profile)

    assert isinstance(measurements, BodyMeasurements)
    assert measurements.confidence > 0.9
    assert math.isclose(measurements.shoulder_width_m, 0.46, abs_tol=0.01)
    assert math.isclose(measurements.hip_width_m, 0.34, abs_tol=0.01)
    assert measurements.chest_width_m > measurements.waist_width_m


def _calibrate(poses, min_samples: int = 10):  # noqa: ANN001, ANN202
    model = BodyModel()
    cal = BodyCalibrator(duration_s=1.0, min_samples=min_samples, min_visibility=0.6, max_yaw_deg=20.0)
    cal.start(0.0)
    for i, pose in enumerate(poses):
        state = model.update(pose, 1280, 720, i / 30.0)
        assert state is not None
        out = cal.update(state)
        if out is not None:
            return out, cal
    return None, cal


def test_calibration_at_a_laptop_needs_only_the_shoulders():
    """Seated at a laptop: hips, knees, ankles and wrists are out of view. Calibration still works;
    seen parts are measured, unseen parts follow the measured shoulders (not the old 'all joints')."""

    def seated(i: int) -> PoseResult:
        p = _synthetic_pose(shoulder_width_m=0.42, hip_width_m=0.32, torso_m=0.52, timestamp_ms=i * 33)
        p.visibility[[LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE]] = 0.1
        p.visibility[[LEFT_WRIST, RIGHT_WRIST]] = 0.2
        return p

    profile, cal = _calibrate([seated(i) for i in range(40)])
    assert profile is not None, cal.status_message
    k = 0.42 / 0.38
    assert math.isclose(profile.shoulder_width_m, 0.42, abs_tol=0.02)
    assert math.isclose(profile.upper_arm_m, math.hypot(0.08, 0.30), abs_tol=0.02)  # elbows seen
    assert math.isclose(profile.hip_width_m, 0.30 * k, abs_tol=1e-6)  # estimated, not the hidden joints
    assert math.isclose(profile.thigh_m, 0.43 * k, abs_tol=1e-6)
    assert math.isclose(profile.forearm_m, 0.25 * k, abs_tol=1e-6)
    assert "estimated from shoulders" in cal.status_message and "forearm" in cal.status_message


def test_calibration_uses_limbs_from_the_frames_they_are_seen_in():
    def pose(i: int) -> PoseResult:
        p = _synthetic_pose(shoulder_width_m=0.40, hip_width_m=0.30, torso_m=0.50, timestamp_ms=i * 33)
        if i % 2:  # every other frame the hips drop out of view
            p.visibility[[LEFT_HIP, RIGHT_HIP]] = 0.1
        p.visibility[[RIGHT_ELBOW, RIGHT_WRIST]] = 0.1  # one arm hidden: the other side still counts
        return p

    profile, cal = _calibrate([pose(i) for i in range(40)])
    assert profile is not None, cal.status_message
    assert math.isclose(profile.hip_width_m, 0.30, abs_tol=0.02)
    assert math.isclose(profile.torso_length_m, 0.50, abs_tol=0.02)
    assert math.isclose(profile.forearm_m, math.hypot(0.04, 0.26), abs_tol=0.02)
    assert "estimated" not in cal.status_message


def test_calibration_works_after_a_full_turn():
    """Turning around once leaves the smoothed yaw near 360 deg; facing the mirror again must still count."""
    model = BodyModel()
    t_s = 0.0
    for deg in np.linspace(0.0, 360.0, 121):  # one full turn in 4 s (90 deg/s)
        model.update(_synthetic_pose(yaw_rad=math.radians(float(deg))), 1280, 720, t_s)
        t_s += 1 / 30.0
    for _ in range(30):  # settle while facing the mirror
        state = model.update(_synthetic_pose(), 1280, 720, t_s)
        t_s += 1 / 30.0
    assert state is not None and abs(state.yaw) > math.radians(300)  # unwrapped, as the renderer needs
    assert state.facing_front

    cal = BodyCalibrator(duration_s=1.0, min_samples=10, min_visibility=0.6, max_yaw_deg=20.0)
    cal.start(t_s)
    profile = None
    for _ in range(40):
        state = model.update(_synthetic_pose(), 1280, 720, t_s)
        profile = cal.update(state) or profile
        t_s += 1 / 30.0
    assert profile is not None, cal.status_message


def test_failed_calibration_says_why():
    model = BodyModel()
    cal = BodyCalibrator(duration_s=1.0, min_samples=10, min_visibility=0.6, max_yaw_deg=20.0)
    cal.start(0.0)
    for i in range(40):
        state = model.update(_synthetic_pose(yaw_rad=math.radians(45.0)), 1280, 720, i / 30.0)
        cal.update(state)
    assert cal.result is None
    assert "turned 45 deg" in cal.status_message, cal.status_message


def test_calibration_still_fails_without_shoulders():
    def no_shoulders(i: int) -> PoseResult:
        p = _synthetic_pose(timestamp_ms=i * 33)
        p.visibility[[LEFT_SHOULDER, RIGHT_SHOULDER]] = 0.2
        return p

    profile, cal = _calibrate([no_shoulders(i) for i in range(40)])
    assert profile is None and "failed" in cal.status_message


def test_calibration_corrects_a_shrunken_mediapipe_scale():
    """Live case: seated close to the camera, every segment came out ~0.6x (shoulders 0.21 m)."""
    samples = [
        {
            "shoulder_width_m": 0.21,
            "hip_width_m": 0.12,
            "torso_length_m": 0.43,
            "upper_arm_m": 0.20,
            "forearm_m": math.nan,
            "thigh_m": math.nan,
            "shin_m": math.nan,
            "chest_width_ratio": 1.35,
            "hip_width_ratio": 2.6,
        }
    ] * 20
    profile, measured, estimated = profile_from_samples(samples)
    scale = 0.28 / 0.21
    assert math.isclose(profile.shoulder_width_m, 0.28, abs_tol=1e-6)
    assert math.isclose(profile.torso_length_m, 0.43 * scale, abs_tol=1e-6)  # proportions kept
    assert math.isclose(profile.upper_arm_m, 0.20 * scale, abs_tol=1e-6)
    assert profile.hip_width_ratio == 1.0  # 2.6 is arms/lap, not hips
    assert profile.chest_width_ratio == 1.35
    assert any("scale corrected" in m for m in measured)
    assert estimated == ["forearm", "thigh", "shin"]


def _chest_state(mask: np.ndarray) -> BodyState:

    joints = np.zeros((33, 2), np.float32)
    joints[:, 0], joints[:, 1] = 320.0, 100.0
    joints[LEFT_SHOULDER] = (370.0, 100.0)
    joints[RIGHT_SHOULDER] = (270.0, 100.0)  # span 100 px
    joints[LEFT_HIP] = (350.0, 300.0)
    joints[RIGHT_HIP] = (290.0, 300.0)  # chest row = 100 + 0.3 * 200 = 160
    st = BodyState.__new__(BodyState)
    object.__setattr__(st, "mask", mask)
    object.__setattr__(st, "image_joints_px", joints)
    object.__setattr__(st, "frame_size_px", (640, 480))
    return st


def test_chest_ratio_ignores_arms_beside_the_body():
    from tryon.body import _measure_mask_chest_ratio

    mask = np.zeros((480, 640), np.uint8)
    mask[100:320, 270:370] = 255  # torso 100 px = shoulder span -> ratio 1.0
    mask[100:320, 240:262] = 255  # arms held a little away: separate outline runs
    mask[100:320, 378:400] = 255
    assert _measure_mask_chest_ratio(_chest_state(mask)) == pytest.approx(1.0, abs=0.03)
    # arms pressed against the body (laptop): one run 160 px -> implausible, rejected not clipped
    mask[100:320, 240:400] = 255
    assert _measure_mask_chest_ratio(_chest_state(mask)) is None
