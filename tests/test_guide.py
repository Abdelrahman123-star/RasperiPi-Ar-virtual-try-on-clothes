"""The on-screen messages that tell a person where to stand."""

from dataclasses import replace

import numpy as np
import pytest

from tryon.body import LEFT_HIP, LEFT_SHOULDER, RIGHT_HIP, RIGHT_SHOULDER
from tryon.garments import default_body_profile
from tryon.guide import Advice, DressGate, GuideBanner, PositionGuide, judge_position, torso_distance_m
from tryon.reconstruct.preview import body_state

SIZE = (640, 480)


def person(cx=320.0, shoulder_y=140.0, torso=130.0, hip_vis=0.95, confidence=1.0):
    state = body_state(default_body_profile(), 0.0)
    state.image_joints_px[LEFT_SHOULDER] = (cx + 50, shoulder_y)
    state.image_joints_px[RIGHT_SHOULDER] = (cx - 50, shoulder_y)
    state.image_joints_px[LEFT_HIP] = (cx + 35, shoulder_y + torso)
    state.image_joints_px[RIGHT_HIP] = (cx - 35, shoulder_y + torso)
    state.visibility[[LEFT_HIP, RIGHT_HIP]] = hip_vis
    return replace(state, tracking_confidence=confidence)


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (None, Advice.NOBODY),
        (person(confidence=0.2), Advice.NOBODY),
        (person(), None),
        (person(shoulder_y=180, torso=230), Advice.TOO_CLOSE),
        (person(shoulder_y=40, hip_vis=0.1), Advice.TOO_CLOSE),
        (person(shoulder_y=40), Advice.HEAD_CUT),
        (person(hip_vis=0.1), Advice.HIPS_HIDDEN),
        (person(shoulder_y=360), Advice.HIPS_HIDDEN),
        (person(torso=60), Advice.TOO_FAR),
        (person(cx=120), Advice.MOVE_RIGHT),
        (person(cx=520), Advice.MOVE_LEFT),
    ],
)
def test_each_mistake_gets_its_message(state, expected):
    assert judge_position(state, SIZE) is expected


def test_directions_flip_for_a_picture_that_is_not_mirrored():
    assert judge_position(person(cx=120), SIZE, mirrored=False) is Advice.MOVE_LEFT


def test_depth_decides_the_distance():
    assert judge_position(person(), SIZE, distance_m=1.0) is Advice.TOO_CLOSE
    assert judge_position(person(), SIZE, distance_m=2.4) is None
    assert judge_position(person(), SIZE, distance_m=3.8) is Advice.TOO_FAR
    # while "Step back" is showing, a little past the limit is not enough
    assert judge_position(person(), SIZE, distance_m=1.45) is None
    assert judge_position(person(), SIZE, distance_m=1.45, current=Advice.TOO_CLOSE) is Advice.TOO_CLOSE


def test_torso_distance_reads_the_chest_and_ignores_empty_depth():
    depth = np.full((240, 320), 2400, np.uint16)
    assert torso_distance_m(person(), depth, 640) == pytest.approx(2.4)
    assert torso_distance_m(person(), np.zeros((240, 320), np.uint16), 640) is None


def _run(guide, state, start, seconds):
    for k in range(int(seconds * 30) + 1):
        guide.update(state, start + k / 30, SIZE)
    return start + seconds


def test_hold_still_then_ready_then_the_text_goes_away():
    guide = PositionGuide()
    t = _run(guide, person(), 0.0, 0.5)
    assert guide.advice is Advice.HOLD_STILL and not guide.ready
    t = _run(guide, person(), t, 1.5)
    assert guide.ready and guide.text(t)[0] == "Perfect"
    assert guide.text(t + 3.0) == ("", "")


def test_moving_while_holding_still_starts_again():
    guide = PositionGuide()
    for k in range(90):
        guide.update(person(cx=250 + 2 * k), k / 30, SIZE)
    assert not guide.ready


def test_once_ready_short_glitches_are_ignored_but_leaving_resets():
    guide = PositionGuide()
    t = _run(guide, person(), 0.0, 2.0)
    t = _run(guide, person(hip_vis=0.1), t, 1.0)  # arms in front of the hips for a second
    assert guide.ready
    t = _run(guide, person(cx=120), t, 5.0)  # standing to one side is fine
    assert guide.ready
    _run(guide, None, t, 2.5)
    assert not guide.ready and guide.advice is Advice.NOBODY


def test_banner_draws_only_when_there_is_text():
    frame = np.full((480, 640, 3), 120, np.uint8)
    banner = GuideBanner()
    assert banner.apply(frame, "") is frame
    shown = banner.apply(frame, "Step back", "Your head is out of the picture")
    assert shown is not frame and (frame == 120).all() and (shown != 120).any()


def test_clothes_fade_while_the_body_cannot_be_read():
    gate = DressGate(fade_s=0.4)
    assert gate.update(Advice.HOLD_STILL, 0.1) == 1.0
    assert gate.update(Advice.HIPS_HIDDEN, 0.2) == 0.5
    assert gate.update(Advice.TOO_CLOSE, 0.3) == 0.0
    assert gate.update(Advice.READY, 0.4) == 1.0
    assert DressGate(enabled=False).update(Advice.HIPS_HIDDEN, 5.0) == 1.0
