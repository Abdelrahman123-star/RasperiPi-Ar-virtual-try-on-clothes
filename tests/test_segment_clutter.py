"""Flat-lay photos with other things around the edges (real bed photos, 2026-12-10)."""

import numpy as np

from tryon.reconstruct.images import segment_garment


def _cluttered_photo() -> tuple[np.ndarray, np.ndarray]:
    """Dark T shape on a shaded light sheet, with other objects covering part of the photo edges."""
    rng = np.random.default_rng(0)
    h, w = 800, 650
    shade = np.linspace(215, 165, h, dtype=np.float32)[:, None, None]
    img = np.clip(shade + rng.normal(0, 4, (h, w, 3)), 0, 255).astype(np.uint8)
    truth = np.zeros((h, w), bool)
    truth[160:740, 150:500] = True  # body
    truth[160:330, 40:610] = True  # sleeves
    img[truth] = (60, 100, 130)
    img[0:110, 420:650] = (80, 110, 70)  # another garment, top right
    img[360:700, 0:60] = (40, 40, 45)  # dark item, left edge (not touching the garment)
    img[420:640, 590:650] = (30, 30, 30)  # dark item, right edge
    img[770:800, 0:330] = (120, 85, 60)  # floor under the sheet
    img[0:50, 0:260] = (25, 25, 25)  # phone / charger
    return img, truth


def test_cluttered_border_still_finds_the_garment():
    img, truth = _cluttered_photo()
    seg = segment_garment(img)
    found = seg.mask > 0
    recall = np.count_nonzero(found & truth) / np.count_nonzero(truth)
    iou = np.count_nonzero(found & truth) / np.count_nonzero(found | truth)
    assert not seg.check.errors, seg.check.errors
    assert recall > 0.99, f"recall {recall:.3f}"
    # Known limit: shaded sheet squeezed between sleeves and clutter can be included (IoU ~0.80 here).
    assert iou > 0.75, f"IoU {iou:.2f}"


def test_empty_sheet_is_still_rejected():
    img = np.full((800, 650, 3), 200, np.uint8)
    assert segment_garment(img).check.errors


def test_floor_around_the_sheet_is_not_taken_with_the_garment():
    rng = np.random.default_rng(1)
    img = np.clip(np.array((130, 90, 55)) + rng.normal(0, 14, (800, 650, 3)), 0, 255).astype(np.uint8)
    img[0:760, 60:650] = np.clip(208 + rng.normal(0, 4, (760, 590, 3)), 0, 255)  # sheet on a floor
    truth = np.zeros((800, 650), bool)
    truth[170:700, 200:480] = True
    truth[170:320, 90:590] = True
    img[truth] = (35, 35, 45)
    seg = segment_garment(img)
    found = seg.mask > 0
    iou = np.count_nonzero(found & truth) / np.count_nonzero(found | truth)
    assert not seg.check.errors, seg.check.errors
    assert iou > 0.95, f"IoU {iou:.2f}"
