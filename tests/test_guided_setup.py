"""The five steps a person goes through at the mirror: position, face, arms, measure, try on."""

import math
from dataclasses import replace

import numpy as np
import pytest

from tryon.body import LEFT_ELBOW, LEFT_SHOULDER, RIGHT_ELBOW, RIGHT_SHOULDER, BodyCalibrator
from tryon.garments import default_body_profile
from tryon.guide import Advice, DressGate, GuidedSetup, PositionGuide, Step, arm_angles_deg
from tryon.guide_overlay import draw_hints
from tryon.reconstruct.preview import body_state


def person(turn_deg=0.0, arms_deg=25.0, facing=True):
    state = body_state(default_body_profile(), 0.0)
    for shoulder, elbow, side in ((LEFT_SHOULDER, LEFT_ELBOW, 1), (RIGHT_SHOULDER, RIGHT_ELBOW, -1)):
        x, y = state.image_joints_px[shoulder]
        a = math.radians(arms_deg)
        state.image_joints_px[elbow] = (x + side * 80 * math.sin(a), y + 80 * math.cos(a))
    state.visibility[:] = 1.0
    return replace(state, yaw=math.radians(turn_deg), facing_front=facing, tracking_confidence=1.0)


class Mirror:
    """A guide that already says the position is good, plus the setup and a calibrator."""

    def __init__(self, mirrored=True):
        self.guide = PositionGuide(mirrored)
        self.guide.ready, self.guide.advice = True, Advice.READY
        self.setup = GuidedSetup(mirrored)
        self.calibrator = BodyCalibrator()
        self.t = 0.0
        self.profile = None

    def run(self, state, seconds):
        for _ in range(round(seconds * 30)):
            self.t += 1 / 30
            now = replace(state, t=self.t) if state is not None else None
            feed = self.setup.update(self.guide, now, self.calibrator, self.t)
            if feed and now is not None and self.calibrator.active:
                result = self.calibrator.update(now)
                if self.setup.running and not self.calibrator.active:
                    self.setup.finished(result, self.t)
                self.profile = result or self.profile
        return self

    def text(self):
        return self.setup.text(self.guide, self.calibrator, self.t)


def test_arm_angles_are_read_from_the_elbows():
    assert arm_angles_deg(person(arms_deg=25)) == pytest.approx((25, 25), abs=0.5)
    hidden = person()
    hidden.visibility[LEFT_ELBOW] = 0.1
    assert arm_angles_deg(hidden) is None


def test_nothing_starts_before_the_position_is_good():
    m = Mirror()
    m.guide.ready, m.guide.advice = False, Advice.TOO_CLOSE
    m.run(person(), 2.0)
    assert m.setup.step is Step.POSITION and not m.calibrator.active
    assert m.text() == ("Step back", "")


@pytest.mark.parametrize(
    ("turn", "mirrored", "words"),
    [
        (35, True, "Turn a little to your left"),
        (-35, True, "Turn a little to your right"),
        (35, False, "Turn a little to your right"),
    ],
)
def test_a_turned_person_is_told_which_way_to_turn(turn, mirrored, words):
    m = Mirror(mirrored).run(person(turn_deg=turn), 2.0)
    assert m.setup.step is Step.FACE and not m.calibrator.active
    assert m.text()[0] == words


def test_someone_with_their_back_to_the_mirror():
    m = Mirror().run(person(turn_deg=180, facing=False), 1.0)
    assert m.text()[0] == "Turn around"


def test_arms_down_asks_for_the_arms():
    m = Mirror().run(person(arms_deg=5), 2.0)
    assert m.setup.step is Step.ARMS and not m.calibrator.active
    assert m.text()[0] == "Move your arms out a bit"


def test_a_good_pose_is_measured_and_then_dressed():
    m = Mirror().run(person(), 1.5)
    assert m.setup.step is Step.MEASURE and not m.setup.dressed
    m.run(person(), 2.5)
    assert m.setup.dressed and m.profile is not None and not m.setup.estimated


def test_dropping_the_arms_pauses_the_measurement_and_does_not_fail_it():
    m = Mirror().run(person(), 1.5)
    before = m.calibrator.progress(m.t)
    m.run(person(arms_deg=5), 6.0)
    assert m.calibrator.active and m.setup.step is Step.ARMS
    assert m.calibrator.progress(m.t) == pytest.approx(before, abs=0.05)
    m.run(person(), 2.0)
    assert m.setup.dressed and m.profile is not None


def test_a_single_bad_moment_does_not_change_the_message():
    m = Mirror().run(person(), 1.0)
    m.run(person(arms_deg=5), 0.2)
    assert m.setup.step is Step.MEASURE


@pytest.mark.parametrize("state", [person(turn_deg=35), person(turn_deg=60), person(arms_deg=3)])
def test_nobody_is_stuck_for_ever(state):
    m = Mirror().run(state, 16.0)
    assert m.setup.dressed and m.setup.estimated
    assert m.text() == ("Let's try clothes on", "Using an estimated size")


def test_once_dressed_turning_and_moving_the_arms_is_free():
    m = Mirror().run(person(), 4.0)
    m.run(person(turn_deg=90, arms_deg=5), 30.0)
    assert m.setup.dressed and not m.calibrator.active


def test_the_next_person_starts_from_the_beginning():
    m = Mirror().run(person(), 4.0)
    m.guide.ready, m.guide.advice = False, Advice.NOBODY
    m.run(None, 0.5)
    assert m.setup.step is Step.POSITION and not m.setup.estimated


def test_walking_off_while_measuring_cancels():
    m = Mirror().run(person(), 1.5)
    m.guide.ready, m.guide.advice = False, Advice.TOO_CLOSE
    m.run(person(), 0.2)
    assert not m.calibrator.active and m.setup.step is Step.POSITION


def test_measuring_by_hand_is_left_alone():
    m = Mirror()
    m.calibrator.start(0.0)
    assert m.setup.update(m.guide, person(arms_deg=3), m.calibrator, 0.1)
    assert m.calibrator.active and not m.setup.running


def test_someone_who_never_finds_the_spot_gets_clothes_in_the_end():
    m = Mirror()
    m.guide.ready, m.guide.advice = False, Advice.HIPS_HIDDEN
    m.run(person(), 20.0)
    assert not m.setup.dressed
    m.run(person(), 6.0)
    assert m.setup.dressed and m.setup.estimated


def test_clothes_stay_hidden_until_the_person_is_measured():
    gate = DressGate(enabled=False, fade_s=0.4, alpha=0.0)
    assert gate.update(Advice.READY, 1.0, dressed=False) == 0.0
    assert gate.update(Advice.READY, 0.2, dressed=True) == pytest.approx(0.5)
    assert gate.update(Advice.READY, 0.4, dressed=True) == 1.0


@pytest.mark.parametrize("step", list(Step))
def test_every_step_can_be_drawn(step):
    layer = np.zeros((480, 640, 4), np.uint8)
    drawn = draw_hints(layer, step, Advice.TOO_CLOSE, person(), 0.5)
    assert drawn == (step in (Step.POSITION, Step.ARMS, Step.MEASURE))
    assert layer.any() == drawn
