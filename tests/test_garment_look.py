"""Striped sleeves, straightening when facing the mirror, live body lengths and the room light map."""

import math
import types

import cv2
import numpy as np
import pytest

from tryon import fit_watch
from tryon.body import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from tryon.reconstruct.images import reattach_striped_parts
from tryon.reconstruct.landmarks import SleeveLandmarks, _repair_cuff
from tryon.render.camera_math import compute_fold_map, compute_light_map, straighten_small_yaw

PINK, WHITE = (205, 160, 155), (238, 238, 240)


def _photo(sheet=WHITE, gap_px=12):
    rgb = np.full((500, 500, 3), sheet, np.uint8)
    rgb[120:450, 180:380] = PINK  # body of the shirt
    rgb[130:200, 180 - gap_px - 70 : 180 - gap_px] = PINK  # sleeve end, beyond a stripe in the sheet's colour
    mask = np.zeros((500, 500), np.uint8)
    mask[120:450, 180:380] = 255
    return rgb, mask


def test_sleeve_cut_off_by_a_stripe_is_joined_back_on():
    rgb, mask = _photo()
    out = reattach_striped_parts(rgb, mask)
    assert out[165, 110] == 255  # beyond the stripe
    assert out[165, 174] == 255  # the stripe itself
    assert out[400, 100] == 0  # plain sheet stays out


def test_fabric_far_from_the_garment_is_not_joined_on():
    rgb, mask = _photo(gap_px=105)
    assert np.array_equal(reattach_striped_parts(rgb, mask), mask)


def test_garment_in_the_sheet_colour_is_left_alone():
    rgb, mask = _photo(sheet=PINK)
    assert np.array_equal(reattach_striped_parts(rgb, mask), mask)


def test_cuff_found_on_the_shoulder_is_taken_from_the_other_sleeve():
    bad = SleeveLandmarks((100, 100), (110, 200), (101, 102), (20, 160), (-1, 0), 0.3)
    good = SleeveLandmarks((300, 100), (290, 200), (370, 160), (330, 230), (1, 0), 0.8)
    fixed = _repair_cuff(bad, good, cx=200.0, half_w=120.0)
    assert fixed.hem_top == (30, 160)
    assert fixed.hem_bottom == (70, 230)
    assert fixed.axis[0] < 0
    assert _repair_cuff(good, bad, cx=200.0, half_w=120.0) is good


def _turned(deg: float) -> np.ndarray:
    j = np.zeros((33, 3), np.float32)
    a = math.radians(deg)
    j[LEFT_SHOULDER] = [0.17 * math.cos(a), 0.5, -0.17 * math.sin(a)]
    j[RIGHT_SHOULDER] = [-0.17 * math.cos(a), 0.5, 0.17 * math.sin(a)]
    j[LEFT_HIP], j[RIGHT_HIP] = [0.1, 0, 0], [-0.1, 0, 0]
    return j


def _yaw_deg(j: np.ndarray) -> float:
    d = j[LEFT_SHOULDER] - j[RIGHT_SHOULDER]
    return math.degrees(math.atan2(-float(d[2]), float(d[0])))


@pytest.mark.parametrize(
    ("measured", "shown"), [(13, 0), (-13, 0), (190, 180), (60, 60), (-90, -90), (35, 35)]
)
def test_only_small_turns_are_straightened(measured, shown):
    off = (_yaw_deg(straighten_small_yaw(_turned(measured))) - shown + 180) % 360 - 180
    assert abs(off) < 0.1


def test_straightening_fades_in_smoothly():
    shown = [_yaw_deg(straighten_small_yaw(_turned(d))) for d in range(0, 46)]
    steps = np.diff(shown)
    assert np.all(steps > -1e-3) and steps.max() < 3.0


def _feed_lengths(monkeypatch, lengths: dict[str, float], with_depth: bool):
    monkeypatch.setattr(fit_watch, "depth_joints", lambda *a, **k: (np.zeros((33, 3)), np.ones(33, bool)))
    monkeypatch.setattr(fit_watch, "measure_visible_sample", lambda *a: lengths)
    monkeypatch.setattr(fit_watch, "measure_body", lambda *a: dict.fromkeys(fit_watch.LIVE_KEYS, math.nan))
    monkeypatch.setattr(fit_watch, "outline_depth_mm", lambda *a: np.zeros((4, 4), np.uint16))
    live = fit_watch.LiveBodyMeasure(min_samples=5)
    depth = np.zeros((4, 4), np.uint16) if with_depth else None
    for i in range(10):
        state = types.SimpleNamespace(
            t=float(i),
            yaw=0.0,
            facing_front=True,
            visibility=np.ones(33),
            tracking_confidence=1.0,
            image_joints_px=np.zeros((33, 2)),
            frame_size_px=(640, 480),
            mask=None,
        )
        live.update(state, depth, 530.0)
    return live


LENGTHS = {"shoulder_width_m": 0.34, "torso_length_m": 0.56, "upper_arm_m": 0.31, "forearm_m": 0.9}


def test_live_measuring_updates_lengths_from_the_depth_sensor(monkeypatch):
    from tryon.garments.skeleton import default_body_profile

    base = default_body_profile()
    profile, _ = _feed_lengths(monkeypatch, LENGTHS, with_depth=True).refined(base, side_depth_known=False)
    assert profile.shoulder_width_m == pytest.approx(0.34)
    assert profile.torso_length_m == pytest.approx(0.56)
    assert profile.upper_arm_m == pytest.approx(0.31)
    assert profile.forearm_m == base.forearm_m  # 90 cm is not a forearm


def test_lengths_are_not_measured_without_a_depth_sensor(monkeypatch):
    from tryon.garments.skeleton import default_body_profile

    live = _feed_lengths(monkeypatch, LENGTHS, with_depth=False)
    assert live.refined(default_body_profile(), side_depth_known=False) is None


def test_light_map_follows_the_shadow_in_the_room():
    frame = np.full((480, 640, 3), 180, np.uint8)
    frame[:, :320] = 60
    person = np.full((480, 640), 255, np.uint8)
    light = compute_light_map(frame, person)
    assert light[30, 5] < 100 < light[30, 75]
    flat = compute_light_map(np.full((480, 640, 3), 120, np.uint8), None)
    assert np.all(np.abs(flat.astype(int) - 128) <= 2)
    assert cv2.resize(light, (8, 6)).shape == (6, 8)


def test_fold_map_keeps_creases_and_ignores_trousers_and_the_background():
    frame = np.full((240, 320, 3), 170, np.uint8)
    frame[60:140, 156:162] = 145  # a crease in the shirt
    frame[190:] = 25  # dark trousers
    person = np.zeros((240, 320), np.uint8)
    person[20:, 60:260] = 255
    folds = compute_fold_map(frame, person).astype(int)
    assert folds[100, 159] < 120  # the crease is darker than flat cloth
    assert abs(folds[100, 110] - 128) <= 3  # flat cloth stays flat
    assert abs(folds[232, 160] - 128) <= 6  # trousers are not one big fold
    assert abs(folds[100, 20] - 128) <= 1  # nothing outside the person


def test_dark_trousers_do_not_darken_the_bottom_of_the_garment():
    frame = np.full((480, 640, 3), 210, np.uint8)
    frame[300:] = 30
    light = compute_light_map(frame, np.full((480, 640), 255, np.uint8)).astype(int)
    assert np.abs(light[5] - light[55]).max() == 0


def test_the_hem_of_the_worn_top_is_not_copied_as_a_fold():
    frame = np.full((240, 320, 3), 210, np.uint8)
    frame[170:] = 30
    folds = compute_fold_map(frame, np.full((240, 320), 255, np.uint8)).astype(int)
    assert np.abs(folds[150:, 60:260] - 128).max() <= 3
