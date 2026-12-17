"""Change clothes and save pictures without a keyboard: hold a hand on an on-screen button for one second.

The buttons sit just above shoulder height, an arm's length to each side of the person, so they can
be reached from any distance. Resting, T-pose and arms straight up do not touch them.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tryon.body import (
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BodyState,
)
from tryon.guide import darken

HOLD_S = 1.0
SIDE = 1.35  # button distance from the shoulder centre, in torso lengths
ABOVE = 0.35  # and above it
RADIUS = 0.22
STACK = 2.3  # a second button on one side goes this many radii above the first
PHOTO_DELAY_S = 5  # time to get from the button into the pose to be saved
_MIN_VIS = 0.5
_HANDS = ((LEFT_INDEX, LEFT_WRIST), (RIGHT_INDEX, RIGHT_WRIST))


@dataclass
class Button:
    action: str
    label: str
    side: int  # -1 screen left, +1 screen right
    center: tuple[int, int] = (0, 0)
    progress: float = 0.0
    since: float | None = None
    fired: bool = False  # the hand must leave before it can press again


class Countdown:
    """Delay between pressing "Photo" and saving, so the button press is not in the picture."""

    def __init__(self, seconds: float = PHOTO_DELAY_S) -> None:
        self.seconds = seconds
        self._end: float | None = None

    @property
    def running(self) -> bool:
        return self._end is not None

    def start(self, now_s: float) -> None:
        self._end = now_s + self.seconds

    def text(self, now_s: float) -> str:
        return f"Photo in {int(np.ceil(max(self._end - now_s, 0.0)))}" if self._end is not None else ""

    def finished(self, now_s: float) -> bool:
        """True once, when the time is up."""
        if self._end is None or now_s < self._end:
            return False
        self._end = None
        return True


class HandButtons:
    def __init__(self) -> None:
        self.buttons: list[Button] = []
        self.radius = 0
        self._anchor: np.ndarray | None = None  # smoothed (shoulder x, shoulder y, torso length)
        self._canvas: np.ndarray | None = None

    def set_choices(self, choices: list[tuple[str, str, int]]) -> None:
        """choices: (action, label, side). Keeps hold progress when nothing changed."""
        if [(b.action, b.label, b.side) for b in self.buttons] != choices:
            self.buttons = [Button(*c) for c in choices]

    def reset(self) -> None:
        self._anchor = None
        for button in self.buttons:
            button.since, button.progress, button.fired = None, 0.0, False

    def update(self, state: BodyState | None, now_s: float, frame_size: tuple[int, int]) -> str | None:
        """Place the buttons and return an action when one has been held long enough."""
        if state is None or state.tracking_confidence < 0.9:
            self.reset()
            return None
        w, h = frame_size
        px, vis = state.image_joints_px, state.visibility
        shoulders = (px[LEFT_SHOULDER] + px[RIGHT_SHOULDER]) / 2
        torso = float(np.linalg.norm((px[LEFT_HIP] + px[RIGHT_HIP]) / 2 - shoulders))
        target = np.array([shoulders[0], shoulders[1], torso], np.float64)
        hands = [
            px[tip] if vis[tip] >= _MIN_VIS else px[wrist]
            for tip, wrist in _HANDS
            if max(vis[tip], vis[wrist]) >= _MIN_VIS
        ]
        near = any(np.hypot(*(hand - b.center)) < 1.8 * self.radius for hand in hands for b in self.buttons)
        if self._anchor is None:
            self._anchor = target
        elif not near:  # hold still while a hand is coming
            self._anchor += 0.1 * (target - self._anchor)
        x, y, length = self._anchor
        self.radius = int(max(RADIUS * length, 0.06 * h))
        action = None
        taken: list[int] = []  # sides that already hold a button
        for button in self.buttons:
            lift = STACK * self.radius * taken.count(button.side)
            taken.append(button.side)
            button.center = (
                int(np.clip(x + button.side * SIDE * length, self.radius, w - self.radius)),
                int(np.clip(y - ABOVE * length - lift, self.radius, h - self.radius)),
            )
            if not any(np.hypot(*(hand - button.center)) <= self.radius for hand in hands):
                button.since, button.progress, button.fired = None, 0.0, False
                continue
            if button.fired:
                continue
            button.since = now_s if button.since is None else button.since
            button.progress = min((now_s - button.since) / HOLD_S, 1.0)
            if button.progress >= 1.0:
                button.fired, button.progress, action = True, 0.0, button.action
        return action

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Buttons on a copy of the (already mirrored) picture."""
        if not self.buttons or self._anchor is None:
            return frame
        if self._canvas is None or self._canvas.shape != frame.shape:
            self._canvas = np.empty_like(frame)
        np.copyto(self._canvas, frame)
        for b in self.buttons:
            x, y, r = *b.center, self.radius
            x0, y0 = max(x - r, 0), max(y - r, 0)
            patch = self._canvas[y0 : y + r, x0 : x + r]
            yy, xx = np.ogrid[y0 - y : y0 - y + patch.shape[0], x0 - x : x0 - x + patch.shape[1]]
            darken(patch, 0.5, xx * xx + yy * yy <= r * r)  # inside the circle only
            cv2.circle(self._canvas, b.center, r, (255, 255, 255, 255), 2, cv2.LINE_AA)
            if b.progress > 0:
                cv2.ellipse(
                    self._canvas,
                    b.center,
                    (r, r),
                    -90,
                    0,
                    360 * b.progress,
                    (80, 220, 80, 255),
                    6,
                    cv2.LINE_AA,
                )
            scale = r / 55.0
            (tw, th), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            if tw > 1.6 * r:  # keep the word inside the circle
                scale *= 1.6 * r / tw
                (tw, th), _ = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.putText(
                self._canvas,
                b.label,
                (x - tw // 2, y + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (255, 255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return self._canvas
