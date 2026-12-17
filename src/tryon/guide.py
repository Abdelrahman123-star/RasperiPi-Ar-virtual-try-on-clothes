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
    LEFT_HIP,
    LEFT_SHOULDER,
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
RETRY_S = 2.0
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

    def __init__(self, enabled: bool = True, fade_s: float = 0.4) -> None:
        self.enabled = enabled
        self.fade_s = fade_s
        self.alpha = 1.0

    def update(self, advice: Advice, dt_s: float) -> float:
        target = 0.0 if self.enabled and advice in self.BLOCKING else 1.0
        step = max(dt_s, 0.0) / self.fade_s
        self.alpha += float(np.clip(target - self.alpha, -step, step))
        return self.alpha


class AutoMeasure:
    """Measures each new person once, as soon as they stand well. No key needed."""

    def __init__(self) -> None:
        self.done = False
        self.running = False  # this class started the calibration that is in progress
        self._retry_t = 0.0
        self._message = ("", "")
        self._message_until = 0.0

    def update(self, guide: PositionGuide, calibrator: BodyCalibrator, facing: bool, now_s: float) -> None:
        if guide.advice is Advice.NOBODY and not guide.ready:
            self.done = False  # they left: the next person is measured again
        if self.running and not guide.ready:
            calibrator.cancel()
            self.running = False
        if guide.ready and facing and not self.done and not calibrator.active and now_s >= self._retry_t:
            calibrator.start(now_s)
            self.running = True
            self._message_until = 0.0

    def finished(self, profile: BodyProfile | None, now_s: float) -> None:
        self.running = False
        self._message_until = now_s + RESULT_TEXT_S
        if profile is None:
            self._retry_t = now_s + RETRY_S
            self._message = ("Face the mirror", "Arms a little away from your body")
        else:
            self.done = True
            self._message = ("Perfect", f"Shoulders {profile.shoulder_width_m * 100:.0f} cm")

    def text(self, calibrator: BodyCalibrator, now_s: float) -> tuple[str, str] | None:
        """Text that replaces the position advice, or None."""
        if self.running:
            left = calibrator.duration_s * (1.0 - calibrator.progress(now_s))
            # arms away from the sides: the chest width can only be read where the arm does not touch it
            return "Hold still, arms a little out", f"Measuring you... {max(math.ceil(left), 1)}"
        return self._message if now_s < self._message_until else None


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
