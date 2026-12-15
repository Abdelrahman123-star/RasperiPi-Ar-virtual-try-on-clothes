"""Numbers that say how well a drawn garment fits the person in one picture.

All inputs are boolean/uint8 pictures of the same size, so every score can be checked by hand.
"""

from __future__ import annotations

import cv2
import numpy as np

DARK_LUMA = 14  # darker than any cloth in a lit room: an unlit sliver of geometry


def coverage(garment: np.ndarray, torso: np.ndarray, arms: np.ndarray) -> float:
    """Share of the person's torso (arms in front excluded) that the garment covers."""
    wanted = torso & ~arms
    return float((garment & wanted).sum()) / max(int(wanted.sum()), 1)


def spill(garment: np.ndarray, person: np.ndarray, slack_px: int = 6) -> float:
    """Share of garment pixels outside the person's outline (a few pixels of slack for loose cloth)."""
    grown = cv2.dilate(person.astype(np.uint8), np.ones((2 * slack_px + 1, 2 * slack_px + 1), np.uint8)) > 0
    return float((garment & ~grown).sum()) / max(int(garment.sum()), 1)


def holes(before: np.ndarray, after: np.ndarray, sleeve: np.ndarray, cut: np.ndarray) -> int:
    """Garment pixels removed by the arm cut-out where the sleeve is (there should be none)."""
    return int((before & ~after & sleeve & cut).sum())


def dark_pixels(image_bgr: np.ndarray, region: np.ndarray) -> int:
    """Near-black pixels in a region, such as broken edges around the collar."""
    luma = image_bgr @ np.array([0.114, 0.587, 0.299])
    return int((region & (luma < DARK_LUMA)).sum())


def shoulder_bare(garment: np.ndarray, person: np.ndarray, image_px: np.ndarray) -> float:
    """Share (%) of the top of the shoulders left uncovered; NaN unless the person faces the camera.

    Looks at the person's pixels above each shoulder joint, between the joint and the neck.
    """
    left, right = image_px[11], image_px[12]
    span = float(left[0] - right[0])
    torso = float(np.linalg.norm((image_px[23] + image_px[24]) / 2 - (left + right) / 2))
    if abs(span) < 0.45 * torso:
        return float("nan")
    region = np.zeros(person.shape, bool)
    for joint in (left, right):
        inner = joint[0] - 0.3 * span * np.sign(joint[0] - (left[0] + right[0]) / 2) * np.sign(span)
        x0, x1 = sorted((int(joint[0]), int(inner)))
        y1 = int(joint[1])
        region[max(y1 - int(0.3 * abs(span)), 0) : max(y1, 0), max(x0, 0) : max(x1, 0)] = True
    region &= person
    total = int(region.sum())
    return 100.0 * int((region & ~garment).sum()) / total if total else float("nan")


def sleeve_on_arm(covered: np.ndarray, image_px: np.ndarray, sleeve_end: float) -> float:
    """Share (%) of the upper arm from shoulder to cuff that has sleeve (or the real arm) over it."""
    points = []
    for shoulder, elbow in ((11, 13), (12, 14)):
        arm = image_px[elbow] - image_px[shoulder]
        if float(np.linalg.norm(arm)) < 15:  # pointing at the camera: nothing to see
            continue
        for k in np.linspace(0.15, 0.9, 16) * min(sleeve_end, 1.0):
            x, y = (image_px[shoulder] + k * arm).astype(int)
            if 0 <= y < covered.shape[0] and 0 <= x < covered.shape[1]:
                points.append(bool(covered[y, x]))
    return 100.0 * float(np.mean(points)) if points else float("nan")
