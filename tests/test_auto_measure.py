"""Measuring a person automatically, with real lengths from depth."""

from dataclasses import replace

import numpy as np
import pytest

from tryon.body import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    BodyCalibrator,
    depth_joints,
)
from tryon.garments import default_body_profile
from tryon.guide import Advice, AutoMeasure, PositionGuide
from tryon.reconstruct.preview import body_state

SIZE = (640, 480)
FOCAL = 532.6
Z = 2.4


def person(shoulder_m=0.40, torso_m=0.50):
    """Joint pixels of a person Z metres away with the given real lengths."""
    state = body_state(default_body_profile(), 0.0)
    half = shoulder_m / 2 * FOCAL / Z
    torso = torso_m * FOCAL / Z
    px = state.image_joints_px
    px[:] = (320, 150)
    px[LEFT_SHOULDER], px[RIGHT_SHOULDER] = (320 + half, 150), (320 - half, 150)
    px[LEFT_HIP], px[RIGHT_HIP] = (320 + 0.7 * half, 150 + torso), (320 - 0.7 * half, 150 + torso)
    px[LEFT_ELBOW], px[RIGHT_ELBOW] = (320 + half, 150 + 0.6 * torso), (320 - half, 150 + 0.6 * torso)
    return replace(state, frame_size_px=SIZE, facing_front=True, yaw=0.0, mask=None)


def test_depth_gives_real_lengths():
    depth = np.full((240, 320), int(Z * 1000), np.uint16)
    points, ok = depth_joints(person().image_joints_px, depth, SIZE, FOCAL)
    assert ok[[LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP]].all()
    assert np.linalg.norm(points[LEFT_SHOULDER] - points[RIGHT_SHOULDER]) == pytest.approx(0.40, abs=0.005)


def test_the_wall_behind_is_not_measured():
    state = person()
    depth = np.full((240, 320), 3800, np.uint16)  # wall
    mask = np.zeros((240, 320), np.uint8)
    x, y = (state.image_joints_px[LEFT_SHOULDER] / 2).astype(int)
    depth[y - 3 : y + 4, x - 3 : x + 1] = 2400  # the body covers part of the window
    mask[y - 3 : y + 4, x - 3 : x + 1] = 255
    points, ok = depth_joints(state.image_joints_px, depth, SIZE, FOCAL, mask)
    assert ok[LEFT_SHOULDER] and -points[LEFT_SHOULDER, 2] == pytest.approx(2.4)
    assert not ok[RIGHT_SHOULDER]  # no part of the person there


def _calibrate(depth):
    calibrator = BodyCalibrator()
    calibrator.start(0.0)
    profile = None
    for k in range(95):
        profile = profile or calibrator.update(replace(person(0.43, 0.55), t=k / 30), depth, FOCAL)
    return calibrator, profile


def test_calibration_prefers_depth_and_falls_back_without_it():
    calibrator, profile = _calibrate(np.full((240, 320), int(Z * 1000), np.uint16))
    assert calibrator.used_depth
    # the flat test picture has no chest curve, so joints are taken 10 cm behind the skin
    behind = (Z + 0.10) / Z
    assert profile.shoulder_width_m == pytest.approx(0.43 * behind, abs=0.01)
    assert profile.torso_length_m == pytest.approx(0.55 * behind, abs=0.01)
    calibrator, profile = _calibrate(np.zeros((240, 320), np.uint16))  # too close: no readings
    assert not calibrator.used_depth and profile is not None


def test_each_new_person_is_measured_once():
    guide, calibrator, measure = PositionGuide(), BodyCalibrator(), AutoMeasure()
    guide.ready, guide.advice = True, Advice.READY
    measure.update(guide, calibrator, True, 1.0)
    assert measure.running and calibrator.active
    assert measure.text(calibrator, 2.0) == ("Hold still, arms a little out", "Measuring you... 2")
    calibrator.cancel()
    measure.finished(default_body_profile(), 4.0)
    assert measure.text(calibrator, 5.0)[0] == "Perfect"
    measure.update(guide, calibrator, True, 8.0)
    assert not calibrator.active  # already measured
    guide.ready, guide.advice = False, Advice.NOBODY  # they walk away
    measure.update(guide, calibrator, False, 12.0)
    guide.ready, guide.advice = True, Advice.READY  # someone else arrives
    measure.update(guide, calibrator, True, 20.0)
    assert calibrator.active


def test_moving_away_cancels_and_failure_retries_later():
    guide, calibrator, measure = PositionGuide(), BodyCalibrator(), AutoMeasure()
    guide.ready, guide.advice = True, Advice.READY
    measure.update(guide, calibrator, True, 0.0)
    guide.ready, guide.advice = False, Advice.TOO_CLOSE
    measure.update(guide, calibrator, True, 1.0)
    assert not calibrator.active and not measure.running
    guide.ready, guide.advice = True, Advice.READY
    measure.update(guide, calibrator, True, 2.0)
    calibrator.cancel()
    measure.finished(None, 5.0)
    measure.update(guide, calibrator, True, 5.5)
    assert not calibrator.active
    measure.update(guide, calibrator, True, 7.5)
    assert calibrator.active
