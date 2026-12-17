"""What the guided setup draws on the mirror: an outline to stand in, the arm pose, a progress ring.

Everything is drawn in place on the transparent BGRA layer that the renderer puts over the clothes.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from tryon.body import LEFT_ELBOW, LEFT_SHOULDER, RIGHT_ELBOW, RIGHT_SHOULDER, BodyState
from tryon.guide import ARM_LIMIT_DEG, Advice, Step, arm_angles_deg

WHITE = (230, 230, 230, 230)
GREEN = (80, 220, 80, 255)
AMBER = (40, 180, 255, 255)
ARM_TARGET_DEG = 25.0  # drawn a bit beyond the limit, so copying the picture is enough


class ScreenNotice:
    """Text drawn on a copy of the camera frame (the frame is already mirrored, so it reads right).

    Costs nothing while there is no message; the copy reuses one buffer."""

    def __init__(self, duration_s: float = 12.0) -> None:
        self.duration_s = duration_s
        self._text = ""
        self._until = 0.0
        self._canvas: np.ndarray | None = None

    def show(self, text: str, now_s: float) -> None:
        self._text, self._until = text, now_s + self.duration_s

    def apply(self, frame: np.ndarray, now_s: float, busy_text: str = "") -> np.ndarray:
        text = busy_text or (self._text if now_s < self._until else "")
        if not text:
            return frame
        if self._canvas is None or self._canvas.shape != frame.shape:
            self._canvas = np.empty_like(frame)
        np.copyto(self._canvas, frame)
        h, w = frame.shape[:2]
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
        scale = min(w / 1100.0, 0.94 * w / max(tw, 1))
        org = (int(0.03 * w), int(0.07 * h))
        for color, thickness in (((0, 0, 0, 255), 3), ((255, 255, 255, 255), 1)):
            cv2.putText(
                self._canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
            )
        return self._canvas


def draw_hints(
    layer: np.ndarray, step: Step, advice: Advice, state: BodyState | None, progress: float
) -> bool:
    """Draw the help for this step. Returns False (and draws nothing) when the step needs none."""
    h, w = layer.shape[:2]
    line = max(int(h / 200), 2)
    if step is Step.POSITION:
        good = advice in (Advice.HOLD_STILL, Advice.READY)
        _outline(layer, GREEN if good else WHITE, line)
        return True
    if step is Step.ARMS and state is not None:
        _arms(layer, state, line)
        return True
    if step is Step.MEASURE:
        _ring(layer, (int(w - 0.13 * h), int(0.17 * h)), int(0.075 * h), progress, line)
        return True
    return False


def _outline(layer: np.ndarray, color: tuple[int, int, int, int], line: int) -> None:
    """Head, shoulders and body at the size a person has when they stand at a good distance."""
    h, w = layer.shape[:2]

    def at(x: float, y: float) -> tuple[int, int]:
        return int(w / 2 + x * h), int(y * h)

    cv2.ellipse(layer, at(0, 0.165), (int(0.052 * h), int(0.068 * h)), 0, 0, 360, color, line, cv2.LINE_AA)
    half = [(0.03, 0.245), (0.13, 0.285), (0.155, 0.43), (0.17, 0.565), (0.105, 0.575), (0.10, 0.78)]
    for side in (-1, 1):
        points = np.array([at(side * x, y) for x, y in half], np.int32)
        cv2.polylines(layer, [points], False, color, line, cv2.LINE_AA)
    cv2.line(layer, at(0, 0.60), at(0, 0.78), color, line, cv2.LINE_AA)


def _arms(layer: np.ndarray, state: BodyState, line: int) -> None:
    """Where the upper arms should go, from the person's own shoulders. An arm turns green when it is out."""
    j = state.image_joints_px
    angles = arm_angles_deg(state)
    mid_x = (j[LEFT_SHOULDER][0] + j[RIGHT_SHOULDER][0]) / 2
    span = abs(float(j[LEFT_SHOULDER][0] - j[RIGHT_SHOULDER][0]))
    length = max(1.45 * span, 0.15 * layer.shape[0])
    for k, (shoulder, _) in enumerate(((LEFT_SHOULDER, LEFT_ELBOW), (RIGHT_SHOULDER, RIGHT_ELBOW))):
        out = 1 if j[shoulder][0] >= mid_x else -1
        a = math.radians(ARM_TARGET_DEG)
        start = (int(j[shoulder][0]), int(j[shoulder][1]))
        end = (int(start[0] + out * length * math.sin(a)), int(start[1] + length * math.cos(a)))
        done = angles is not None and angles[k] >= ARM_LIMIT_DEG[0]
        cv2.arrowedLine(layer, start, end, GREEN if done else AMBER, line + 1, cv2.LINE_AA, tipLength=0.12)


def _ring(layer: np.ndarray, center: tuple[int, int], r: int, progress: float, line: int) -> None:
    cv2.circle(layer, center, r, (0, 0, 0, 150), -1, cv2.LINE_AA)
    cv2.circle(layer, center, r, WHITE, line, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(layer, center, (r, r), -90, 0, 360 * min(progress, 1.0), GREEN, 2 * line, cv2.LINE_AA)
    text = f"{int(100 * min(progress, 1.0))}%"
    scale = r / 55.0
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    org = (center[0] - tw // 2, center[1] + th // 2)
    cv2.putText(layer, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255, 255), 2, cv2.LINE_AA)
