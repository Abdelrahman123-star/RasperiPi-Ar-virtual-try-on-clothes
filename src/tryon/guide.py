"""Tells the person in front of the mirror where to stand, with large text on the picture.

Works from the pose alone; a depth picture (millimetres, same view) makes the distance exact.
"""

from __future__ import annotations

import math
from collections import deque
from enum import Enum

import cv2
import numpy as np

from tryon.body import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    BodyCalibrator,
    BodyProfile,
    BodyState,
)


class Advice(Enum):
    NOBODY = ("Stand in front of the mirror", "")
    TOO_CLOSE = ("Step back", "")
    HEAD_CUT = ("Step back", "Your head is out of the picture")
    HIPS_HIDDEN = ("Show your hips", "Step back a little")
    TOO_FAR = ("Come closer", "")
    MOVE_LEFT = ("Move left", "")
    MOVE_RIGHT = ("Move right", "")
    HOLD_STILL = ("Hold still", "")
    READY = ("Perfect", "")


# Distance with depth (metres), and without it the shoulder-to-hip length as a share of the picture
# height (turning sideways does not change it). The second value applies while the message is up, so
# it does not flicker at the limit.
TOO_CLOSE_M = (1.4, 1.5)
TOO_FAR_M = (3.2, 3.0)
TOO_CLOSE_TORSO = (0.42, 0.39)
TOO_FAR_TORSO = (0.16, 0.18)
SIDE_LIMIT = (0.30, 0.36)  # shoulder centre this close to a picture edge
HEAD_ABOVE_SHOULDERS = 0.5  # room the head needs, in torso lengths
MIN_VIS = 0.5
SWITCH_S = 0.4  # a new message must last this long
SWITCH_AFTER_READY_S = 1.5  # longer once ready: people raise their arms and turn around
STILL_S = 1.5
STILL_MOVE = 0.025  # allowed movement while "still", as a share of the picture width
GONE_S = 2.0  # nobody this long: the next person starts over
READY_TEXT_S = 2.0
RESULT_TEXT_S = 3.0


def torso_distance_m(state: BodyState, depth_mm: np.ndarray, frame_w: int) -> float | None:
    """Median depth around the chest, or None when the sensor has no reading there."""
    j = state.image_joints_px
    chest = 0.3 * (j[LEFT_HIP] + j[RIGHT_HIP]) / 2 + 0.7 * (j[LEFT_SHOULDER] + j[RIGHT_SHOULDER]) / 2
    scale = depth_mm.shape[1] / frame_w
    x, y = int(chest[0] * scale), int(chest[1] * scale)
    window = depth_mm[max(y - 7, 0) : max(y + 8, 0), max(x - 7, 0) : max(x + 8, 0)]
    read = window[window > 0]
    if window.size == 0 or read.size < 0.25 * window.size:
        return None
    return float(np.median(read)) / 1000.0


def judge_position(
    state: BodyState | None,
    frame_size: tuple[int, int],
    distance_m: float | None = None,
    mirrored: bool = True,
    current: Advice | None = None,
) -> Advice | None:
    """The one thing to fix first, or None when the position is good."""
    if state is None or state.tracking_confidence < 0.5:
        return Advice.NOBODY
    w, h = frame_size
    j, vis = state.image_joints_px, state.visibility
    shoulders = (j[LEFT_SHOULDER] + j[RIGHT_SHOULDER]) / 2
    hips = (j[LEFT_HIP] + j[RIGHT_HIP]) / 2
    torso = float(np.linalg.norm(hips - shoulders)) / h
    hips_seen = max(vis[LEFT_HIP], vis[RIGHT_HIP]) >= MIN_VIS and hips[1] < 0.97 * h
    head_cut = shoulders[1] - HEAD_ABOVE_SHOULDERS * torso * h < 0

    def limit(pair: tuple[float, float], advice: Advice) -> float:
        return pair[1] if current is advice else pair[0]

    if distance_m is not None:
        if distance_m < limit(TOO_CLOSE_M, Advice.TOO_CLOSE):
            return Advice.TOO_CLOSE
    elif (hips_seen and torso > limit(TOO_CLOSE_TORSO, Advice.TOO_CLOSE)) or (head_cut and not hips_seen):
        return Advice.TOO_CLOSE
    if head_cut:
        return Advice.HEAD_CUT
    if not hips_seen:
        return Advice.HIPS_HIDDEN
    if distance_m is not None:
        if distance_m > limit(TOO_FAR_M, Advice.TOO_FAR):
            return Advice.TOO_FAR
    elif torso < limit(TOO_FAR_TORSO, Advice.TOO_FAR):
        return Advice.TOO_FAR
    x = float(shoulders[0]) / w
    moving = current in (Advice.MOVE_LEFT, Advice.MOVE_RIGHT)
    edge = SIDE_LIMIT[1] if moving else SIDE_LIMIT[0]
    # in a mirror picture your right is screen right; in a plain camera picture it is the opposite
    if x < edge:
        return Advice.MOVE_RIGHT if mirrored else Advice.MOVE_LEFT
    if x > 1.0 - edge:
        return Advice.MOVE_LEFT if mirrored else Advice.MOVE_RIGHT
    return None


class PositionGuide:
    """Keeps the messages calm over time. `ready` stays True while the same person moves around."""

    def __init__(self, mirrored: bool = True) -> None:
        self.mirrored = mirrored
        self.ready = False
        self.advice: Advice = Advice.NOBODY
        self._candidate: Advice | None = None
        self._candidate_t = 0.0
        self._ready_t = 0.0
        self._track: deque[tuple[float, float, float]] = deque()

    def update(
        self,
        state: BodyState | None,
        now_s: float,
        frame_size: tuple[int, int],
        depth_mm: np.ndarray | None = None,
    ) -> Advice:
        distance = None
        if state is not None and depth_mm is not None:
            distance = torso_distance_m(state, depth_mm, frame_size[0])
        problem = judge_position(state, frame_size, distance, self.mirrored, self.advice)
        if self.ready:
            # standing a bit to the side is fine once measured and trying clothes on
            if problem in (Advice.MOVE_LEFT, Advice.MOVE_RIGHT):
                problem = None
            wait = GONE_S if problem is Advice.NOBODY else SWITCH_AFTER_READY_S
            if problem is not None and self._held(problem, now_s, wait):
                self.ready = False
                self.advice = problem
                self._track.clear()
            elif problem is None:
                self._candidate = None
            return self.advice
        if problem is not None:
            self._track.clear()
            if problem is self.advice:
                self._candidate = None
            elif self._held(problem, now_s, SWITCH_S):
                self.advice = problem
            return self.advice
        self._candidate = None
        x, y = (state.image_joints_px[LEFT_SHOULDER] + state.image_joints_px[RIGHT_SHOULDER]) / 2
        self._track.append((now_s, float(x), float(y)))
        while now_s - self._track[0][0] > STILL_S:
            self._track.popleft()
        points = np.array([p[1:] for p in self._track])
        if float(np.ptp(points, axis=0).max()) > STILL_MOVE * frame_size[0]:
            self._track.clear()
            self._track.append((now_s, float(x), float(y)))
        if now_s - self._track[0][0] >= STILL_S - 0.1:
            self.ready, self._ready_t, self.advice = True, now_s, Advice.READY
        else:
            self.advice = Advice.HOLD_STILL
        return self.advice

    def _held(self, advice: Advice, now_s: float, seconds: float) -> bool:
        if advice is not self._candidate:
            self._candidate, self._candidate_t = advice, now_s
        return now_s - self._candidate_t >= seconds

    def text(self, now_s: float) -> tuple[str, str]:
        """(headline, detail) to show now; empty when nothing needs saying."""
        if self.advice is Advice.READY and now_s - self._ready_t > READY_TEXT_S:
            return "", ""
        return self.advice.value


class DressGate:
    """How visible the clothes should be: they fade away while the body cannot be read properly.

    With the hips out of the picture or the person too close, the tracker only guesses where the body
    is, and clothes drawn from a guess look wrong. The message on screen says what to do.
    """

    BLOCKING = (Advice.TOO_CLOSE, Advice.HIPS_HIDDEN)

    def __init__(self, enabled: bool = True, fade_s: float = 0.4, alpha: float = 1.0) -> None:
        self.enabled = enabled
        self.fade_s = fade_s
        self.alpha = alpha

    def update(self, advice: Advice, dt_s: float, dressed: bool = True) -> float:
        target = 0.0 if not dressed or (self.enabled and advice in self.BLOCKING) else 1.0
        step = max(dt_s, 0.0) / self.fade_s
        self.alpha += float(np.clip(target - self.alpha, -step, step))
        return self.alpha


class Step(Enum):
    POSITION = "position"  # walk into the frame, right distance, stand still
    FACE = "face"  # turn towards the mirror
    ARMS = "arms"  # move the arms a little away from the body
    MEASURE = "measure"  # hold that for a few seconds
    TRY_ON = "try on"  # measured (or given an estimated size): clothes are shown


# Each limit has a second, easier value that applies once the check has passed, so it does not flicker.
FACE_LIMIT_DEG = (15.0, 19.0)  # the calibrator accepts frames up to 20 deg
ARM_LIMIT_DEG = (16.0, 12.0)  # angle between shoulder->elbow and straight down; hanging arms read 3-10
ARM_MAX_DEG = 100.0  # higher than this the arms are raised, not "a little out"
CHECK_HOLD_S = 0.4  # a new problem must last this long before the step changes back
GIVE_UP_S = 15.0  # stuck this long on facing / arms / measuring: go on with an estimated size
POSITION_GIVE_UP_S = 25.0  # someone is there but never stands in a usable spot (e.g. sitting at a laptop)


def turn_deg(state: BodyState) -> float:
    """How far the body is turned from facing the camera, -180..180, + = toward screen right."""
    return math.degrees(math.atan2(math.sin(state.yaw), math.cos(state.yaw)))


def arm_angles_deg(state: BodyState) -> tuple[float, float] | None:
    """Angle of each upper arm away from straight down in the picture, or None if one is not visible."""
    j, vis = state.image_joints_px, state.visibility
    out = []
    for shoulder, elbow in ((LEFT_SHOULDER, LEFT_ELBOW), (RIGHT_SHOULDER, RIGHT_ELBOW)):
        if min(vis[shoulder], vis[elbow]) < MIN_VIS:
            return None
        dx, dy = j[elbow] - j[shoulder]
        out.append(math.degrees(math.atan2(abs(float(dx)), float(dy))))
    return out[0], out[1]


class GuidedSetup:
    """Walks each new person through position -> face -> arms -> measure, then lets them try clothes on.

    Measuring only counts time while every check passes: a wrong pose pauses it. A person who cannot
    get through within GIVE_UP_S continues with an estimated size, so nobody is stuck.
    """

    def __init__(self, mirrored: bool = True) -> None:
        self.mirrored = mirrored
        self.step = Step.POSITION
        self.running = False  # this class started the calibration that is in progress
        self.estimated = False  # gave up measuring: the caller should use a default body
        self._blocked_s = 0.0
        self._position_s = 0.0
        self._last_t: float | None = None
        self._problem: Step | None = None
        self._problem_s = 0.0
        self._turn = 0.0
        self._message = ("", "")
        self._message_until = 0.0

    @property
    def dressed(self) -> bool:
        return self.step is Step.TRY_ON

    def _restart(self, calibrator: BodyCalibrator) -> None:
        if self.running:
            calibrator.cancel()
        self.running = False
        self.step, self.estimated = Step.POSITION, False
        self._blocked_s, self._problem, self._problem_s = 0.0, None, 0.0
        self._message_until = 0.0

    def _give_up(self, calibrator: BodyCalibrator, now_s: float) -> None:
        if self.running:
            calibrator.cancel()
        self.running = False
        self.step, self.estimated = Step.TRY_ON, True
        self._say("Let's try clothes on", "Using an estimated size", now_s)

    def _check(self, state: BodyState) -> Step | None:
        """The step whose condition fails first, or None when the pose is good for measuring."""
        self._turn = turn_deg(state)
        face_limit = FACE_LIMIT_DEG[0 if self.step in (Step.POSITION, Step.FACE) else 1]
        if not state.facing_front or abs(self._turn) > face_limit:
            return Step.FACE
        angles = arm_angles_deg(state)
        arm_limit = ARM_LIMIT_DEG[1 if self.step is Step.MEASURE else 0]
        if angles is None or min(angles) < arm_limit or max(angles) > ARM_MAX_DEG:
            return Step.ARMS
        return None

    def update(
        self, guide: PositionGuide, state: BodyState | None, calibrator: BodyCalibrator, now_s: float
    ) -> bool:
        """Call once per loop, before the calibrator is fed. True: feed it this frame."""
        dt = 0.0 if self._last_t is None else min(max(now_s - self._last_t, 0.0), 0.25)
        self._last_t = now_s
        if guide.advice is Advice.NOBODY and not guide.ready:
            self._restart(calibrator)  # they left: the next person starts from the beginning
            self._position_s = 0.0
            return calibrator.active
        if calibrator.active and not self.running:
            return True  # measuring started by hand (key C): not ours to pause
        if self.step is Step.TRY_ON:
            return calibrator.active
        if state is None or not (guide.ready or guide.advice is Advice.HOLD_STILL):
            if not guide.ready:
                self._restart(calibrator)
                if state is not None:
                    self._position_s += dt
                    if self._position_s >= POSITION_GIVE_UP_S:
                        self._give_up(calibrator, now_s)
            return False
        if self.step is Step.POSITION:
            if not guide.ready:
                return False
            self.step = self._check(state) or Step.MEASURE
        problem = self._check(state)
        if problem is None:
            self._problem, self._problem_s = None, 0.0
            self.step = Step.MEASURE
            if not calibrator.active:
                calibrator.start(now_s)
                self.running = True
            return True
        self._problem_s = self._problem_s + dt if problem is self._problem else 0.0
        self._problem = problem
        if self.step is not Step.MEASURE or self._problem_s >= CHECK_HOLD_S:
            self.step = problem
        calibrator.pause(dt)
        self._blocked_s += dt
        if self._blocked_s >= GIVE_UP_S:
            self._give_up(calibrator, now_s)
        return False

    def finished(self, profile: BodyProfile | None, now_s: float) -> None:
        """The calibration ended: with a profile, or None when too few frames were usable."""
        self.running = False
        if profile is None:
            self._blocked_s += 3.0  # a failed attempt counts towards giving up
            return
        self.step, self.estimated = Step.TRY_ON, False
        self._say("Perfect", f"Shoulders {profile.shoulder_width_m * 100:.0f} cm", now_s)

    def _say(self, headline: str, detail: str, now_s: float) -> None:
        self._message = (headline, detail)
        self._message_until = now_s + RESULT_TEXT_S

    def text(self, guide: PositionGuide, calibrator: BodyCalibrator, now_s: float) -> tuple[str, str]:
        """(headline, detail) to show now; empty when nothing needs saying."""
        if now_s < self._message_until:
            return self._message
        if self.step is Step.FACE:
            if abs(self._turn) > 100:
                return "Turn around", "Face the mirror"
            # in a mirror picture screen right is your right, so turning to screen right is undone leftwards
            to_left = (self._turn > 0) == self.mirrored
            return f"Turn a little to your {'left' if to_left else 'right'}", "Face the mirror"
        if self.step is Step.ARMS:
            return "Move your arms out a bit", "So I can see the shape of your body"
        if self.step is Step.MEASURE:
            left = calibrator.duration_s * (1.0 - calibrator.progress(now_s))
            return "Hold still", f"Measuring you... {max(math.ceil(left), 1)}"
        return guide.text(now_s)


def darken(pixels: np.ndarray, keep: float, where: np.ndarray | slice = slice(None)) -> None:
    """Darken a camera picture in place; on a transparent BGRA layer, lay translucent black instead."""
    if pixels.shape[2] == 4:
        pixels[where] = (0, 0, 0, round(255 * (1.0 - keep)))
    else:
        pixels[where] = (pixels[where] * keep).astype(np.uint8)


class GuideBanner:
    """Large centred text near the bottom of a copy of the (already mirrored) picture."""

    def __init__(self) -> None:
        self._canvas: np.ndarray | None = None

    def apply(self, frame: np.ndarray, headline: str, detail: str = "") -> np.ndarray:
        if not headline:
            return frame
        if self._canvas is None or self._canvas.shape != frame.shape:
            self._canvas = np.empty_like(frame)
        np.copyto(self._canvas, frame)
        h, w = frame.shape[:2]
        top = int(h * (0.80 if detail else 0.85))
        band = self._canvas[top : int(h * 0.98)]
        darken(band, 1 / 3)  # behind the text, so it reads on any background
        self._line(headline, h * (0.885 if detail else 0.935), w / 450.0, 2)
        if detail:
            self._line(detail, h * 0.955, w / 900.0, 1)
        return self._canvas

    def _line(self, text: str, baseline: float, scale: float, thickness: int) -> None:
        w = self._canvas.shape[1]
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        if tw > 0.94 * w:
            scale, tw = scale * 0.94 * w / tw, int(0.94 * w)
        org = ((w - tw) // 2, int(baseline))
        cv2.putText(
            self._canvas,
            text,
            org,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
