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
