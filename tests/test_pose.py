from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tryon.config import PROJECT_ROOT
from tryon.pose import MediaPipePoseTracker, PoseResult, compute_inference_size


def test_compute_inference_size_downscales_landscape():
    assert compute_inference_size(1280, 720, 256) == (256, 144)


def test_compute_inference_size_downscales_portrait():
    assert compute_inference_size(480, 640, 256) == (192, 256)


def test_compute_inference_size_never_upscales():
    assert compute_inference_size(200, 150, 256) == (200, 150)


def test_compute_inference_size_rejects_non_positive():
    with pytest.raises(ValueError):
        compute_inference_size(0, 480, 256)


def test_missing_model_fails_loudly(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        MediaPipePoseTracker(tmp_path / "does_not_exist.task")


def test_pose_result_is_frozen():
    res = PoseResult(
        timestamp_ms=10,
        image_landmarks=np.zeros((33, 3), dtype=np.float32),
        world_landmarks=np.zeros((33, 3), dtype=np.float32),
        visibility=np.ones((33,), dtype=np.float32),
    )
    with pytest.raises(AttributeError):
        res.timestamp_ms = 20  # type: ignore[misc]


def test_mediapipe_tracker_smoke_on_blank_frame():
    model = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
    if not model.exists():
        pytest.skip("pose_landmarker_lite.task not downloaded")
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    with MediaPipePoseTracker(model_path=model, inference_width=256, segmentation=True) as tracker:
        # Blank frame should cleanly return None without raising, even with duplicate timestamps.
        assert tracker.process(blank, 0) is None
        assert tracker.process(blank, 0) is None
