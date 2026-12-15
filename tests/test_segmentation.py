"""Tests for tryon.segmentation (class mapping, part labelling, confidence, scheduling, alignment)."""

from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np
import pytest

from tryon.app import apply_runtime_settings, apply_segmentation_override
from tryon.body import (
    LEFT_ANKLE,
    LEFT_EAR,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_KNEE,
    LEFT_PINKY,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ANKLE,
    RIGHT_EAR,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_KNEE,
    RIGHT_PINKY,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from tryon.config import PROJECT_ROOT, load_config
from tryon.pose import PoseResult
from tryon.segmentation import (
    CLASS_NO_DATA,
    EXPECTED_MODEL_LABELS,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    NUM_BODY_PARTS,
    BodyPart,
    BodyPartLabeler,
    MediaPipeMulticlassSegmenter,
    SegClass,
    SegmentationConfig,
    SegmentationPipeline,
    SegmentationResult,
    SegmentationWorker,
    arm_hand_mask,
    class_hint_weight,
    colorize_classes,
    colorize_parts,
    landmarks_to_pixels,
    map_roi_result,
    person_roi,
    result_from_probabilities,
)

W, H = 256, 144


# ----------------------------------------------------------------------------- synthetic person
def _front_pose_px() -> np.ndarray:
    """Front-facing person in mirror space: LEFT_* landmarks on screen-right (larger x)."""
    lm = np.zeros((33, 2), dtype=np.float32)
    lm[NOSE] = (128, 22)
    lm[LEFT_EAR], lm[RIGHT_EAR] = (136, 20), (120, 20)
    lm[MOUTH_LEFT], lm[MOUTH_RIGHT] = (131, 28), (125, 28)
    lm[LEFT_SHOULDER], lm[RIGHT_SHOULDER] = (148, 42), (108, 42)
    lm[LEFT_ELBOW], lm[RIGHT_ELBOW] = (156, 70), (100, 70)
    lm[LEFT_WRIST], lm[RIGHT_WRIST] = (160, 96), (96, 96)
    lm[LEFT_INDEX], lm[RIGHT_INDEX] = (162, 104), (94, 104)
    lm[LEFT_PINKY], lm[RIGHT_PINKY] = (159, 104), (97, 104)
    lm[LEFT_HIP], lm[RIGHT_HIP] = (141, 100), (115, 100)
    lm[LEFT_KNEE], lm[RIGHT_KNEE] = (142, 125), (114, 125)
    lm[LEFT_ANKLE], lm[RIGHT_ANKLE] = (142, 150), (114, 150)
    return lm


def _draw_person(lm: np.ndarray) -> np.ndarray:
    """Render a person mask (uint8 0/255) from pixel-space landmarks."""
    mask = np.zeros((H, W), dtype=np.uint8)

    def p(i: int) -> tuple[int, int]:
        return int(round(lm[i, 0])), int(round(lm[i, 1]))

    torso = np.array([p(LEFT_SHOULDER), p(RIGHT_SHOULDER), p(RIGHT_HIP), p(LEFT_HIP)], dtype=np.int32)
    cv2.fillPoly(mask, [torso], 255)
    cv2.circle(mask, (int((lm[LEFT_EAR, 0] + lm[RIGHT_EAR, 0]) / 2), 20), 11, 255, -1)
    neck_a = 0.5 * (lm[LEFT_SHOULDER] + lm[RIGHT_SHOULDER])
    neck_b = 0.5 * (lm[MOUTH_LEFT] + lm[MOUTH_RIGHT])
    cv2.line(mask, tuple(int(round(v)) for v in neck_a), tuple(int(round(v)) for v in neck_b), 255, 8)
    for a, b, t in (
        (LEFT_SHOULDER, LEFT_ELBOW, 8),
        (RIGHT_SHOULDER, RIGHT_ELBOW, 8),
        (LEFT_ELBOW, LEFT_WRIST, 6),
        (RIGHT_ELBOW, RIGHT_WRIST, 6),
        (LEFT_WRIST, LEFT_INDEX, 6),
        (RIGHT_WRIST, RIGHT_INDEX, 6),
        (LEFT_HIP, LEFT_KNEE, 12),
        (RIGHT_HIP, RIGHT_KNEE, 12),
        (LEFT_KNEE, LEFT_ANKLE, 9),
        (RIGHT_KNEE, RIGHT_ANKLE, 9),
    ):
        cv2.line(mask, p(a), p(b), 255, t)
    return mask


def _label(
    lm: np.ndarray,
    vis: np.ndarray | None = None,
    z: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    labeler: BodyPartLabeler | None = None,
    **kwargs: object,
):
    vis = np.ones(33, dtype=np.float32) if vis is None else vis
    z = np.zeros(33, dtype=np.float32) if z is None else z
    mask = _draw_person(lm) if mask is None else mask
    labeler = labeler or BodyPartLabeler(SegmentationConfig(label_hysteresis=0.0))
    return labeler.label(mask, lm, vis, z, **kwargs)


def _at(parts, x: float, y: float) -> int:
    return int(parts.labels[int(round(y)), int(round(x))])


def _mid(lm: np.ndarray, a: int, b: int) -> tuple[float, float]:
    m = 0.5 * (lm[a] + lm[b])
    return float(m[0]), float(m[1])


# ----------------------------------------------------------------------------- class mapping
def test_seg_class_order_matches_model_labels():
    names = [c.name.lower().replace("_", "-") for c in SegClass]
    assert tuple(names) == EXPECTED_MODEL_LABELS


def test_result_from_probabilities_argmax_and_confidence():
    probs = np.zeros((6, 4, 5), dtype=np.float32)
    probs[SegClass.BACKGROUND] = 0.6
    probs[SegClass.CLOTHES, 1, 2] = 0.9
    probs[SegClass.FACE_SKIN, 3, 4] = 0.7
    res = result_from_probabilities(probs, 42, 1.5)
    assert res.class_mask.shape == (4, 5) and res.class_mask.dtype == np.uint8
    assert res.class_mask[1, 2] == SegClass.CLOTHES
    assert res.class_mask[3, 4] == SegClass.FACE_SKIN
    assert res.class_mask[0, 0] == SegClass.BACKGROUND
    assert res.class_confidence[1, 2] == pytest.approx(0.9)
    assert res.class_confidence.dtype == np.float32
    assert res.timestamp_ms == 42


def test_result_from_probabilities_rejects_wrong_class_count():
    with pytest.raises(ValueError):
        result_from_probabilities(np.zeros((5, 4, 4), dtype=np.float32), 0, 0.0)


# ----------------------------------------------------------------------------- coordinates
def test_landmarks_to_pixels_uses_pixel_centres():
    lm = np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    px = landmarks_to_pixels(lm, 256, 144)
    assert px[0] == pytest.approx([127.5, 71.5])
    assert px[1] == pytest.approx([-0.5, -0.5])
    assert px[2] == pytest.approx([255.5, 143.5])


def test_label_map_has_mask_dimensions_and_types():
    parts = _label(_front_pose_px())
    assert parts.labels.shape == (H, W) and parts.labels.dtype == np.uint8
    assert parts.confidence.shape == (H, W) and parts.confidence.dtype == np.float32
    assert parts.part_visibility.shape == (NUM_BODY_PARTS,)
    assert parts.valid


def test_parts_are_aligned_with_landmarks_front_pose():
    lm = _front_pose_px()
    parts = _label(lm)
    assert _at(parts, 128, 70) == BodyPart.TORSO
    assert _at(parts, *_mid(lm, LEFT_SHOULDER, LEFT_ELBOW)) == BodyPart.LEFT_UPPER_ARM
    assert _at(parts, *_mid(lm, RIGHT_SHOULDER, RIGHT_ELBOW)) == BodyPart.RIGHT_UPPER_ARM
    assert _at(parts, *_mid(lm, LEFT_ELBOW, LEFT_WRIST)) == BodyPart.LEFT_FOREARM
    assert _at(parts, *_mid(lm, RIGHT_ELBOW, RIGHT_WRIST)) == BodyPart.RIGHT_FOREARM
    assert _at(parts, *_mid(lm, LEFT_WRIST, LEFT_INDEX)) == BodyPart.LEFT_HAND
    assert _at(parts, *_mid(lm, RIGHT_WRIST, RIGHT_INDEX)) == BodyPart.RIGHT_HAND
    assert _at(parts, 128, 16) == BodyPart.HEAD
    assert _at(parts, *_mid(lm, LEFT_HIP, LEFT_KNEE)) == BodyPart.LEGS


def test_shifting_the_person_shifts_the_labels():
    lm = _front_pose_px()
    shifted = lm + np.array([30.0, 0.0], dtype=np.float32)
    a = _label(lm)
    b = _label(shifted)
    x, y = _mid(lm, LEFT_ELBOW, LEFT_WRIST)
    assert _at(a, x, y) == BodyPart.LEFT_FOREARM
    assert _at(b, x + 30, y) == BodyPart.LEFT_FOREARM
    np.testing.assert_array_equal(a.labels[:, 20:200], b.labels[:, 50:230])


def test_non_person_pixels_are_none_with_zero_confidence():
    parts = _label(_front_pose_px())
    outside = parts.labels == BodyPart.NONE
    assert outside[0, 0] and outside[H - 1, 0]
    assert np.all(parts.confidence[outside] == 0.0)
    assert np.all((parts.confidence >= 0.0) & (parts.confidence <= 1.0))


# ----------------------------------------------------------------------------- overlap and depth
def _arm_across_chest(lm: np.ndarray) -> np.ndarray:
    lm = lm.copy()
    lm[LEFT_ELBOW] = (150, 72)
    lm[LEFT_WRIST] = (112, 66)
    lm[LEFT_INDEX] = (104, 64)
    lm[LEFT_PINKY] = (106, 68)
    return lm


def test_forearm_in_front_of_torso_wins_over_torso():
    lm = _arm_across_chest(_front_pose_px())
    z = np.zeros(33, dtype=np.float32)
    z[[LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY]] = -0.25  # closer to camera
    parts = _label(lm, z=z)
    assert _at(parts, *_mid(lm, LEFT_ELBOW, LEFT_WRIST)) == BodyPart.LEFT_FOREARM


def test_forearm_behind_torso_does_not_cover_torso():
    lm = _arm_across_chest(_front_pose_px())
    z = np.zeros(33, dtype=np.float32)
    z[[LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY]] = +0.25  # behind the body
    parts = _label(lm, z=z)
    assert _at(parts, *_mid(lm, LEFT_ELBOW, LEFT_WRIST)) == BodyPart.TORSO


def test_crossed_forearms_front_arm_wins_and_crossing_is_less_confident():
    lm = _front_pose_px()
    lm[LEFT_ELBOW], lm[LEFT_WRIST] = (152, 74), (106, 62)
    lm[RIGHT_ELBOW], lm[RIGHT_WRIST] = (104, 74), (150, 62)
    lm[LEFT_INDEX], lm[LEFT_PINKY] = (98, 60), (100, 63)
    lm[RIGHT_INDEX], lm[RIGHT_PINKY] = (158, 60), (156, 63)
    z = np.zeros(33, dtype=np.float32)
    z[[LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX, LEFT_PINKY]] = -0.30  # left arm in front
    z[[RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX, RIGHT_PINKY]] = -0.22
    parts = _label(lm, z=z)
    cross = (128, 68)  # where the two forearms intersect
    assert _at(parts, *cross) == BodyPart.LEFT_FOREARM
    single = _mid(lm, LEFT_ELBOW, LEFT_WRIST)
    single = (single[0] + 10.0, single[1] + 2.6)  # on the left forearm, away from the crossing
    assert _at(parts, *single) == BodyPart.LEFT_FOREARM
    assert (
        parts.confidence[cross[1], cross[0]] < parts.confidence[int(round(single[1])), int(round(single[0]))]
    )


# ----------------------------------------------------------------------------- missing data
def test_invisible_forearm_and_hand_are_excluded_not_guessed():
    lm = _front_pose_px()
    vis = np.ones(33, dtype=np.float32)
    vis[[LEFT_WRIST, LEFT_INDEX, LEFT_PINKY]] = 0.05
    parts = _label(lm, vis=vis)
    assert not np.any(parts.labels == BodyPart.LEFT_FOREARM)
    assert not np.any(parts.labels == BodyPart.LEFT_HAND)
    assert parts.part_visibility[BodyPart.LEFT_FOREARM] == 0.0
    assert parts.part_visibility[BodyPart.LEFT_HAND] == 0.0
    # The right side is unaffected.
    assert np.any(parts.labels == BodyPart.RIGHT_FOREARM)


def test_weakly_visible_forearm_is_kept_near_its_bone_with_lower_confidence():
    lm = _front_pose_px()
    x, y = _mid(lm, LEFT_ELBOW, LEFT_WRIST)
    full = _label(lm)
    vis = np.ones(33, dtype=np.float32)
    vis[[LEFT_WRIST, LEFT_INDEX, LEFT_PINKY]] = 0.35  # MediaPipe often reports this for visible hands
    weak = _label(lm, vis=vis)
    assert _at(weak, x, y) == BodyPart.LEFT_FOREARM
    assert 0.0 < weak.part_visibility[BodyPart.LEFT_FOREARM] < 0.5
    assert weak.confidence[int(round(y)), int(round(x))] < full.confidence[int(round(y)), int(round(x))]
    assert np.count_nonzero(weak.labels == BodyPart.LEFT_FOREARM) <= np.count_nonzero(
        full.labels == BodyPart.LEFT_FOREARM
    )
    vis[[LEFT_WRIST, LEFT_INDEX, LEFT_PINKY]] = 0.1
    assert not np.any(_label(lm, vis=vis).labels == BodyPart.LEFT_FOREARM)


def test_invisible_shoulders_mark_all_person_pixels_unknown():
    lm = _front_pose_px()
    vis = np.ones(33, dtype=np.float32)
    vis[[LEFT_SHOULDER, RIGHT_SHOULDER]] = 0.1
    mask = _draw_person(lm)
    parts = _label(lm, vis=vis, mask=mask)
    assert not parts.valid
    assert np.all(parts.labels[mask > 127] == BodyPart.UNKNOWN)
    assert np.all(parts.confidence == 0.0)


def test_empty_person_mask_gives_invalid_empty_map():
    lm = _front_pose_px()
    parts = _label(lm, mask=np.zeros((H, W), dtype=np.uint8))
    assert not parts.valid
    assert np.all(parts.labels == BodyPart.NONE)


def test_far_person_pixels_become_unknown():
    lm = _front_pose_px()
    mask = _draw_person(lm)
    cv2.rectangle(mask, (230, 0), (250, 20), 255, -1)  # blob far from every bone (e.g. bag, chair)
    parts = _label(lm, mask=mask)
    assert _at(parts, 240, 10) == BodyPart.UNKNOWN
    assert parts.confidence[10, 240] == 0.0


# ----------------------------------------------------------------------------- class hints
def test_class_hint_hair_pulls_pixels_to_head_only_when_trusted():
    lm = _front_pose_px()
    mask = _draw_person(lm)
    cv2.rectangle(mask, (100, 0), (156, 12), 255, -1)  # wide hair, partly beyond the head capsule
    cls = np.zeros((H, W), dtype=np.uint8)
    cls[0:13, 100:157] = SegClass.HAIR
    without = _label(lm, mask=mask, class_mask=cls, class_weight=0.0)
    with_hint = _label(lm, mask=mask, class_mask=cls, class_weight=1.0)
    assert _at(without, 108, 10) == BodyPart.UNKNOWN  # geometry alone is not sure
    assert _at(with_hint, 108, 10) == BodyPart.HEAD
    assert with_hint.class_weight == 1.0 and without.class_weight == 0.0


def test_class_hint_keeps_head_coverings_on_the_head():
    """A headscarf/hood/hat is classed 'clothes' but is still the head region (regression: Stage 0 video)."""
    lm = _front_pose_px()
    mask = _draw_person(lm)
    cv2.rectangle(mask, (110, 0), (146, 6), 255, -1)
    cls = np.zeros((H, W), dtype=np.uint8)
    cls[0:32, 108:148] = SegClass.CLOTHES  # covering over the whole head area
    plain = _label(lm, mask=mask)
    hinted = _label(lm, mask=mask, class_mask=cls, class_weight=1.0)
    head_plain = plain.labels[0:32, 108:148] == BodyPart.HEAD
    head_hinted = hinted.labels[0:32, 108:148] == BodyPart.HEAD
    assert np.count_nonzero(head_plain) > 0
    np.testing.assert_array_equal(head_plain, head_hinted)


def test_class_mask_with_wrong_shape_is_ignored():
    lm = _front_pose_px()
    parts = _label(lm, class_mask=np.zeros((10, 10), dtype=np.uint8), class_weight=1.0)
    assert parts.valid and parts.class_weight == 0.0


def test_class_hint_weight_decays_with_age_and_motion():
    cfg = SegmentationConfig()
    assert class_hint_weight(0.0, 0.0, cfg) == pytest.approx(1.0)
    assert class_hint_weight(100.0, 0.0, cfg) > class_hint_weight(300.0, 0.0, cfg) > 0.0
    assert class_hint_weight(100.0, 1.0, cfg) > class_hint_weight(100.0, 20.0, cfg)
    assert class_hint_weight(cfg.class_max_age_s * 1000.0 + 1.0, 0.0, cfg) == 0.0
    assert class_hint_weight(50.0, None, cfg) == 0.0
    assert class_hint_weight(-5.0, 0.0, cfg) == 0.0


# ----------------------------------------------------------------------------- temporal
def test_hysteresis_keeps_previous_label_on_near_ties():
    lm = _front_pose_px()
    labeler = BodyPartLabeler(SegmentationConfig(label_hysteresis=0.3))
    first = _label(lm, labeler=labeler)
    second = _label(lm, labeler=labeler)
    np.testing.assert_array_equal(first.labels, second.labels)
    # Margins grow with hysteresis, so confidence never drops on an unchanged frame.
    person = first.labels != BodyPart.NONE
    assert np.all(second.confidence[person] >= first.confidence[person] - 1e-6)


# ----------------------------------------------------------------------------- pipeline / threads
class _FakeSegmenter:
    def __init__(self, delay_s: float = 0.0, gate: threading.Event | None = None) -> None:
        self.calls: list[int] = []
        self.delay_s = delay_s
        self.gate = gate
        self.closed = False

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int) -> SegmentationResult | None:
        if self.gate is not None:
            self.gate.wait(timeout=2.0)
        time.sleep(self.delay_s)
        self.calls.append(timestamp_ms)
        h, w = frame_rgb.shape[:2]
        return SegmentationResult(
            timestamp_ms, np.full((h, w), SegClass.CLOTHES, np.uint8), np.ones((h, w), np.float32), 1.0
        )

    def close(self) -> None:
        self.closed = True


def _pose_result(ts: int) -> PoseResult:
    lm_px = _front_pose_px()
    norm = np.zeros((33, 3), dtype=np.float32)
    norm[:, 0] = (lm_px[:, 0] + 0.5) / W
    norm[:, 1] = (lm_px[:, 1] + 0.5) / H
    return PoseResult(
        timestamp_ms=ts,
        image_landmarks=norm,
        world_landmarks=np.zeros((33, 3), dtype=np.float32),
        visibility=np.ones(33, dtype=np.float32),
        segmentation_mask=_draw_person(lm_px),
    )


def test_pipeline_inline_runs_segmenter_every_n_frames_and_aligns_with_pose():
    seg = _FakeSegmenter()
    pipe = SegmentationPipeline(SegmentationConfig(enabled=True, schedule="inline", inline_every_n=3), seg)
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for i in range(7):
        parts = pipe.process(frame, _pose_result(i * 33), i * 33)
    assert seg.calls == [0, 99, 198]
    assert parts is not None and parts.labels.shape == (H, W)
    lm = _front_pose_px()
    assert _at(parts, *_mid(lm, LEFT_ELBOW, LEFT_WRIST)) == BodyPart.LEFT_FOREARM
    assert parts.class_age_ms == pytest.approx(0.0)  # frame 6 was segmented inline
    snap = pipe.snapshot()
    assert snap.parts is parts and snap.classes is not None and snap.frame_rgb is frame
    pipe.close()
    assert seg.closed


def test_pipeline_handles_missing_pose_and_missing_mask():
    pipe = SegmentationPipeline(SegmentationConfig(enabled=True), None)
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    assert pipe.process(frame, None, 0) is None
    no_mask = _pose_result(33)
    no_mask = PoseResult(
        no_mask.timestamp_ms, no_mask.image_landmarks, no_mask.world_landmarks, no_mask.visibility
    )
    assert pipe.process(frame, no_mask, 33) is None
    assert pipe.snapshot().parts is None
    assert pipe.schedule == "geometry-only"
    parts = pipe.process(frame, _pose_result(66), 66)
    assert parts is not None and parts.valid and parts.class_weight == 0.0


def test_worker_keeps_only_latest_frame():
    gate = threading.Event()
    seg = _FakeSegmenter(gate=gate)
    worker = SegmentationWorker(seg)
    worker.start()
    try:
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        worker.submit(frame, 1)
        time.sleep(0.05)  # worker picks up frame 1 and blocks on the gate
        for ts in (2, 3, 4, 5):
            worker.submit(frame, ts)
        gate.set()
        deadline = time.time() + 2.0
        while time.time() < deadline and (worker.latest() is None or worker.latest().timestamp_ms != 5):
            time.sleep(0.01)
        assert worker.latest() is not None and worker.latest().timestamp_ms == 5
        assert seg.calls == [1, 5]  # 2, 3, 4 were overwritten, never queued
        assert worker.dropped == 3
    finally:
        worker.stop()


# ----------------------------------------------------------------------------- config
def test_config_defaults_and_validation():
    cfg = SegmentationConfig.from_dict(None)
    assert not cfg.enabled and cfg.schedule == "thread"
    with pytest.raises(ValueError):
        SegmentationConfig.from_dict({"bogus": 1})
    with pytest.raises(ValueError):
        SegmentationConfig.from_dict({"schedule": "gpu"})
    with pytest.raises(ValueError):
        SegmentationConfig.from_dict({"inline_every_n": 0})


def test_default_yaml_keeps_segmentation_disabled():
    for profile in ("laptop", "pi"):
        cfg = load_config(profile)
        parsed = SegmentationConfig.from_dict(cfg["segmentation"])
        assert parsed.enabled is False


def test_cli_override_maps_choices():
    base = {"segmentation": {"enabled": False}}
    assert apply_segmentation_override({"segmentation": {}}, "off")["segmentation"]["enabled"] is False
    thread = apply_segmentation_override(dict(base, segmentation={}), "thread")["segmentation"]
    assert thread == {"enabled": True, "use_class_model": True, "schedule": "thread"}
    geo = apply_segmentation_override({"segmentation": {}}, "geometry")["segmentation"]
    assert geo == {"enabled": True, "use_class_model": False}
    assert apply_segmentation_override(base, "config") is base


# ----------------------------------------------------------------------------- debug helpers
def test_colorizers_and_arm_mask_shapes():
    lm = _front_pose_px()
    parts = _label(lm)
    assert colorize_parts(parts.labels, parts.confidence).shape == (H, W, 3)
    assert colorize_classes(np.zeros((H, W), np.uint8)).shape == (H, W, 3)
    arms = arm_hand_mask(parts, min_confidence=0.0)
    assert arms.shape == (H, W)
    assert arms[
        int(round(_mid(lm, LEFT_ELBOW, LEFT_WRIST)[1])), int(round(_mid(lm, LEFT_ELBOW, LEFT_WRIST)[0]))
    ]
    assert not arms[70, 128]


# ----------------------------------------------------------------------------- real model
def test_real_model_mask_matches_input_size_and_classes():
    model = PROJECT_ROOT / "models" / "selfie_multiclass_256x256.tflite"
    if not model.exists():
        pytest.skip("selfie_multiclass_256x256.tflite not downloaded")
    seg = MediaPipeMulticlassSegmenter(model)  # constructor verifies the label order
    try:
        frame = np.full((144, 256, 3), 90, dtype=np.uint8)
        res = seg.process(frame, 0)
        assert res is not None
        assert res.class_mask.shape == (144, 256) and res.class_mask.dtype == np.uint8
        assert res.class_confidence.shape == (144, 256)
        assert int(res.class_mask.max()) < 6
        again = seg.process(frame, 0)  # duplicate timestamp must not raise
        assert again is not None and again.timestamp_ms == 1
    finally:
        seg.close()


def test_missing_model_fails_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        MediaPipeMulticlassSegmenter(tmp_path / "nope.tflite")


# ----------------------------------------------------------------------------- person crop (ROI)
def test_person_roi_contains_visible_landmarks_and_is_clamped():
    lm = np.zeros((33, 3), dtype=np.float32)
    lm[:, 0] = np.linspace(0.40, 0.60, 33)
    lm[:, 1] = np.linspace(0.20, 0.90, 33)
    vis = np.ones(33, dtype=np.float32)
    box = person_roi(lm, vis, 1280, 720)
    assert box is not None
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 720
    assert x0 <= 0.40 * 1280 and x1 >= 0.60 * 1280
    assert y0 <= 0.20 * 720 and y1 >= 0.90 * 720 - 1
    # Box side = landmark height (+15% head room; shoulders here are only 8 px apart) * (1 + 2 * pad):
    # taller than the frame, so the height is clamped while the width keeps the full square side.
    side = (0.70 * 720 * 1.15) * 1.6
    assert y1 - y0 == 720
    assert x1 - x0 == pytest.approx(side, abs=1.0)


def test_person_roi_ignores_invisible_landmarks_and_needs_four_points():
    lm = np.full((33, 3), 0.5, dtype=np.float32)
    vis = np.zeros(33, dtype=np.float32)
    assert person_roi(lm, vis, 1280, 720) is None
    vis[:5] = 1.0
    lm[5:, 0] = 0.99  # invisible outliers must not stretch the box
    box = person_roi(lm, vis, 1280, 720, min_side_px=50)
    assert box is not None and box[2] < 0.99 * 1280


class _ColorSegmenter:
    """Fake model: red pixels are CLOTHES, everything else BACKGROUND (on whatever image it receives)."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int) -> SegmentationResult | None:
        self.shapes.append(frame_rgb.shape)
        red = frame_rgb[..., 0] > 128
        cls = np.where(red, SegClass.CLOTHES, SegClass.BACKGROUND).astype(np.uint8)
        return SegmentationResult(timestamp_ms, cls, np.ones(cls.shape, np.float32), 1.0)

    def close(self) -> None:
        pass


def test_roi_mask_maps_back_aligned_to_inference_grid():
    full = np.zeros((720, 1280, 3), dtype=np.uint8)
    full[300:500, 600:700] = (0, 0, 255)  # BGR red block
    box = (440, 160, 960, 680)
    seg = _ColorSegmenter()
    crop = cv2.cvtColor(
        cv2.resize(full[160:680, 440:960], (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )
    res = map_roi_result(seg.process(crop, 0), (box, (1280, 720), (144, 256)))
    assert res.class_mask.shape == (144, 256)
    expected = np.zeros((144, 256), dtype=bool)
    expected[60:100, 120:140] = True  # the red block downscaled by 5
    got = res.class_mask == SegClass.CLOTHES
    inner = np.zeros_like(expected)
    inner[61:99, 121:139] = True
    assert np.all(got[inner])  # interior matches
    grown = cv2.dilate(expected.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert not np.any(got & ~grown)  # no CLOTHES more than 1 px outside the true block
    # Outside the crop box there is no data, not a false "background".
    assert res.class_mask[10, 10] == CLASS_NO_DATA
    assert res.class_mask[70, 100] == SegClass.BACKGROUND


def test_pipeline_uses_full_frame_crop_and_skips_frames_without_pose():
    seg = _ColorSegmenter()
    pipe = SegmentationPipeline(SegmentationConfig(enabled=True, schedule="inline", inline_every_n=1), seg)
    small = np.zeros((H, W, 3), dtype=np.uint8)
    full = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert pipe.process(small, None, 0, full_frame_bgr=full) is None
    assert seg.shapes == []  # no pose -> class model not run
    parts = pipe.process(small, _pose_result(33), 33, full_frame_bgr=full)
    assert seg.shapes == [(256, 256, 3)]  # the person crop, at the model's native size
    snap = pipe.snapshot()
    assert snap.classes is not None and snap.classes.class_mask.shape == (H, W)
    assert parts is not None and parts.valid


def test_runtime_switch_interval_is_opt_in_and_validated():
    original = sys.getswitchinterval()
    try:
        assert apply_runtime_settings({"runtime": {"gil_switch_interval_ms": None}}) == pytest.approx(
            original * 1000.0
        )
        assert apply_runtime_settings({}, 0.5) == pytest.approx(0.5)
        assert apply_runtime_settings({"runtime": {"gil_switch_interval_ms": 2.0}}) == pytest.approx(2.0)
        with pytest.raises(ValueError):
            apply_runtime_settings({"runtime": {"gil_switch_interval_ms": 0}})
    finally:
        sys.setswitchinterval(original)


def test_default_config_keeps_python_switch_interval():
    assert load_config("laptop")["runtime"]["gil_switch_interval_ms"] is None
