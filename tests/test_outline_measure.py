"""Webcam (no depth sensor): body widths are read from the person outline in the renderer's own scale."""

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from tryon.body import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyCalibrator,
    BodyState,
    compute_focal_px,
)
from tryon.depth_body import measure_body, outline_depth_mm, side_half_depth_m
from tryon.garments import default_body_profile
from tryon.reconstruct.preview import body_state
from tryon.render.camera_math import image_matched_depth

FRAME = (1280, 720)
FOCAL = compute_focal_px(FRAME[0], 70.0)
MASK_W = 256  # MediaPipe returns the outline at inference resolution


def person(
    distance: float = 2.2,
    chest: float = 0.17,
    waist: float = 0.15,
    hips: float = 0.18,
    neck: float = 0.12,
    rise: float = 0.05,
    side_on: bool = False,
) -> BodyState:
    """A synthetic person: joints projected at `distance`, outline drawn with the given true sizes (m).

    chest/waist/hips are half widths; side_on draws the torso `chest` wide from the side (half depth).
    """
    state = body_state(default_body_profile(), 80.0 if side_on else 0.0)  # never exactly 90 deg live
    joints = state.joints.copy()
    joints[MOUTH_LEFT] = (0.02, 0.62, 0.05)
    joints[MOUTH_RIGHT] = (-0.02, 0.62, 0.05)
    centre_y = 0.35
    px = np.stack(
        [
            FRAME[0] / 2 + joints[:, 0] * FOCAL / distance,
            FRAME[1] / 2 - (joints[:, 1] - centre_y) * FOCAL / distance,
        ],
        axis=1,
    ).astype(np.float32)
    seen = state.visibility.copy()
    seen[[LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST]] = 0.0  # arms not in the way of the torso

    sh_y, hip_y = 0.5, 0.0
    chest_y, waist_y = sh_y + 0.30 * (hip_y - sh_y), sh_y + 0.65 * (hip_y - sh_y)
    top_half = 0.19 + 0.04 if not side_on else chest
    knots_y = [
        hip_y - 0.2,
        hip_y + 0.03,
        waist_y - 0.03,
        waist_y + 0.03,
        chest_y - 0.03,
        chest_y + 0.03,
        sh_y,
    ]
    knots_w = [hips, hips, waist, waist, chest, chest, top_half]
    if side_on:
        knots_w = [chest] * len(knots_w)
    mh = round(MASK_W * FRAME[1] / FRAME[0])
    mask = np.zeros((mh, MASK_W), np.uint8)
    for row in range(mh):
        y = centre_y + (FRAME[1] / 2 - (row + 0.5) * FRAME[1] / mh) * distance / FOCAL
        if knots_y[0] <= y <= sh_y:
            half = float(np.interp(y, knots_y, knots_w))
        elif sh_y < y <= sh_y + rise:
            half = top_half
        elif sh_y + rise < y <= 0.65:
            half = neck / 2
        elif 0.65 < y <= 0.85:
            half = 0.09  # head
        else:
            continue
        x_m = ((np.arange(MASK_W) + 0.5) * FRAME[0] / MASK_W - FRAME[0] / 2) * distance / FOCAL
        mask[row, np.abs(x_m) <= half] = 255
    return replace(
        state,
        joints=joints,
        image_joints_px=px,
        visibility=seen,
        mask=mask,
        depth_m=distance,
        frame_size_px=FRAME,
        hip_center=0.5 * (joints[LEFT_HIP] + joints[RIGHT_HIP]),
        shoulder_center=0.5 * (joints[LEFT_SHOULDER] + joints[RIGHT_SHOULDER]),
    )


def test_outline_is_at_the_distance_the_renderer_draws_at():
    state = person(distance=2.2)
    outline = outline_depth_mm(state, FOCAL)
    assert outline is not None and outline.shape == (144, MASK_W)
    drawn_at = image_matched_depth(state, *FRAME, FOCAL)
    assert abs(drawn_at - 2.2) < 0.01
    assert set(np.unique(outline)) == {0, round(drawn_at * 1000)}


def test_no_outline_no_measurement():
    assert outline_depth_mm(replace(person(), mask=None), FOCAL) is None
    assert outline_depth_mm(person(), 0.0) is None


@pytest.mark.parametrize(
    "distance, chest, waist, hips, neck, rise",
    [
        (2.2, 0.17, 0.15, 0.18, 0.12, 0.05),
        (1.8, 0.15, 0.13, 0.16, 0.11, 0.04),
        (2.6, 0.20, 0.19, 0.21, 0.14, 0.06),
    ],
)
def test_outline_measures_the_true_body(distance, chest, waist, hips, neck, rise):
    state = person(distance, chest, waist, hips, neck, rise)
    got = measure_body(outline_depth_mm(state, FOCAL), state.image_joints_px, state.visibility, FRAME, FOCAL)
    pixel = distance / FOCAL * FRAME[0] / MASK_W  # one outline pixel, in metres
    assert abs(got["chest_half_width_m"] - chest) <= max(0.015, pixel)
    assert abs(got["waist_half_width_m"] - waist) <= max(0.015, pixel)
    assert abs(got["hip_half_width_m"] - hips) <= max(0.015, pixel)
    assert abs(got["neck_width_m"] - neck) <= max(0.015, 2 * pixel)
    assert abs(got["shoulder_rise_m"] - rise) <= max(0.015, pixel)


def test_side_view_outline_gives_the_chest_depth():
    side = person(chest=0.11, side_on=True)
    half = side_half_depth_m(
        outline_depth_mm(side, FOCAL), side.image_joints_px, side.visibility, FRAME, FOCAL
    )
    assert abs(half - 0.11) <= 0.015
    front = person()
    assert np.isnan(
        side_half_depth_m(
            outline_depth_mm(front, FOCAL), front.image_joints_px, front.visibility, FRAME, FOCAL
        )
    )


def test_calibration_without_depth_sensor_measures_the_outline():
    cal = BodyCalibrator(duration_s=1.0, min_samples=10, min_visibility=0.6, max_yaw_deg=20.0)
    cal.start(0.0)
    profile = None
    for i in range(40):
        profile = cal.update(replace(person(), t=i / 30.0), None, FOCAL) or profile
    assert profile is not None, cal.status_message
    assert cal.used_outline and not cal.used_depth
    assert abs(profile.chest_half_width_m - 0.17) <= 0.015
    assert abs(profile.waist_half_width_m - 0.15) <= 0.015
    assert abs(profile.hip_half_width_m - 0.18) <= 0.015
    assert profile.upper_arm_radius_m == 0.0  # an outline cannot measure it: not guessed from it


def test_the_outline_is_drawn_where_the_mask_says():
    """Guard for the helper itself: the chest row of the drawn mask is as wide as asked."""
    state = person(chest=0.17)
    mask = cv2.resize(state.mask, FRAME, interpolation=cv2.INTER_NEAREST)
    row = int(
        state.image_joints_px[LEFT_SHOULDER, 1]
        + 0.30 * (state.image_joints_px[LEFT_HIP, 1] - state.image_joints_px[LEFT_SHOULDER, 1])
    )
    width_m = (mask[row] > 127).sum() * 2.2 / FOCAL
    assert abs(width_m - 0.34) <= 0.02


def test_side_view_takes_out_the_part_of_the_width_that_still_shows():
    """65 deg from the front: the outline is wider than the depth; the measured width corrects it."""
    a, b, phi = 0.17, 0.11, math.radians(65.0)
    seen = math.sqrt((a * math.cos(phi)) ** 2 + (b * math.sin(phi)) ** 2)  # 0.123 m
    side = replace(person(chest=seen, side_on=True), yaw=phi)
    args = (outline_depth_mm(side, FOCAL), side.image_joints_px, side.visibility, FRAME, FOCAL)
    assert abs(side_half_depth_m(*args) - seen) <= 0.01  # without the turn: too deep
    corrected = side_half_depth_m(*args, yaw_rad=phi, chest_half_width_m=a)
    assert abs(corrected - b) <= 0.01
    # the tracker says "facing the camera" but the outline looks side-on: no reading
    assert math.isnan(side_half_depth_m(*args, yaw_rad=math.radians(20.0), chest_half_width_m=a))


def test_a_side_reading_deeper_than_the_chest_is_wide_is_refused():
    """Live: 29 cm deep for a 28 cm wide chest. Arms swinging beside the body widen the side outline."""
    side = replace(person(chest=0.15, side_on=True), yaw=math.radians(90.0))
    args = (outline_depth_mm(side, FOCAL), side.image_joints_px, side.visibility, FRAME, FOCAL)
    assert math.isnan(side_half_depth_m(*args, yaw_rad=math.radians(90.0), chest_half_width_m=0.14))
    assert abs(side_half_depth_m(*args, yaw_rad=math.radians(90.0), chest_half_width_m=0.17) - 0.15) <= 0.01
