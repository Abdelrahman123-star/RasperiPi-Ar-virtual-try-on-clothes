"""The hand as a pointer, and "hold to press".

The hand is mapped from a box around the person to the whole screen, so every button can be reached
from any distance. A hand hanging down gives no pointer, so standing normally presses nothing.
"""

from __future__ import annotations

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

# the box, in torso lengths from the middle of the shoulders
BOX_HALF_W = 1.2
BOX_TOP = -0.75
BOX_BOTTOM = 0.75
RAISED_BELOW = 0.85  # a hand lower than this (torso lengths under the shoulders) is resting
_MIN_VIS = 0.5
_HANDS = ((LEFT_INDEX, LEFT_WRIST), (RIGHT_INDEX, RIGHT_WRIST))
_SMOOTH = 0.45


class HandCursor:
    def __init__(self) -> None:
        self._pos: np.ndarray | None = None  # 0..1 on the screen

    def update(self, state: BodyState | None) -> tuple[float, float] | None:
        """Pointer position as fractions of the screen, or None when no hand is raised."""
        if state is None or state.tracking_confidence < 0.9:
            self._pos = None
            return None
        px, vis = state.image_joints_px, state.visibility
        shoulders = (px[LEFT_SHOULDER] + px[RIGHT_SHOULDER]) / 2
        torso = float(np.linalg.norm((px[LEFT_HIP] + px[RIGHT_HIP]) / 2 - shoulders))
        if torso < 1.0:
            self._pos = None
            return None
        best: np.ndarray | None = None
        for tip, wrist in _HANDS:
            joint = tip if vis[tip] >= _MIN_VIS else wrist
            if vis[joint] < _MIN_VIS:
                continue
            rel = (px[joint] - shoulders) / torso
            if rel[1] < RAISED_BELOW and (best is None or rel[1] < best[1]):
                best = rel  # the higher hand is the pointer
        if best is None:
            self._pos = None
            return None
        target = np.clip(
            [(best[0] + BOX_HALF_W) / (2 * BOX_HALF_W), (best[1] - BOX_TOP) / (BOX_BOTTOM - BOX_TOP)], 0, 1
        )
        self._pos = target if self._pos is None else self._pos + _SMOOTH * (target - self._pos)
        return float(self._pos[0]), float(self._pos[1])


class Dwell:
    """Fires a target's id once it has been pointed at for `hold_s`. Point away to press it again."""

    def __init__(self, hold_s: float = 1.0) -> None:
        self.hold_s = hold_s
        self.target: str | None = None
        self.progress = 0.0
        self._since = 0.0
        self._locked = False

    def update(self, target: str | None, now_s: float) -> str | None:
        if target != self.target:
            self.target, self._since, self._locked, self.progress = target, now_s, False, 0.0
        if target is None or self._locked:
            return None
        self.progress = min((now_s - self._since) / self.hold_s, 1.0)
        if self.progress < 1.0:
            return None
        self._locked, self.progress = True, 0.0
        return target

    def lock(self, target: str | None, now_s: float) -> None:
        """Whatever is under the pointer now must be left first (a new screen appeared under it)."""
        self.target, self._since, self._locked, self.progress = target, now_s, target is not None, 0.0
