from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from tryon.body import LEFT_HIP, LEFT_SHOULDER, NOSE, RIGHT_HIP, RIGHT_SHOULDER
from tryon.config import PROJECT_ROOT, load_config
from tryon.pose import NUM_LANDMARKS, PoseResult


def _make_pose(yaw_rad: float, timestamp_ms: int) -> PoseResult:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    proj = np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)
    proj[NOSE] = [0.0, 0.68, 0.08]
    proj[LEFT_SHOULDER] = [0.20, 0.50, 0.0]
    proj[RIGHT_SHOULDER] = [-0.20, 0.50, 0.0]
    proj[LEFT_HIP] = [0.15, 0.0, 0.0]
    proj[RIGHT_HIP] = [-0.15, 0.0, 0.0]
    rotated = (proj @ rot.T).astype(np.float32)
    mp_world = rotated.copy()
    mp_world[:, 1] = -mp_world[:, 1]
    mp_world[:, 2] = -mp_world[:, 2]
    img = np.full((NUM_LANDMARKS, 3), 0.5, dtype=np.float32)
    img[LEFT_SHOULDER, 0] = 0.6
    img[RIGHT_SHOULDER, 0] = 0.4
    vis = np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32)
    return PoseResult(
        timestamp_ms=timestamp_ms, image_landmarks=img, world_landmarks=mp_world, visibility=vis
    )


def _load_record_module():
    path = PROJECT_ROOT / "scripts" / "record_session.py"
    spec = importlib.util.spec_from_file_location("record_session", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_serialize_and_deserialize_roundtrip():
    mod = _load_record_module()
    pose = _make_pose(yaw_rad=math.radians(30.0), timestamp_ms=133)
    entry = mod.serialize_pose_frame(4, 0.133, pose)
    restored = mod.deserialize_pose_result(entry)
    assert restored is not None
    assert restored.timestamp_ms == 133
    assert np.allclose(restored.world_landmarks, pose.world_landmarks, atol=1e-4)
    assert np.allclose(restored.image_landmarks, pose.image_landmarks, atol=1e-4)
    assert np.allclose(restored.visibility, pose.visibility, atol=1e-3)


def test_serialize_none_frame():
    mod = _load_record_module()
    entry = mod.serialize_pose_frame(0, 0.0, None)
    assert entry["detected"] is False
    assert mod.deserialize_pose_result(entry) is None


def test_evaluate_session_passes_smooth_90_deg_turn():
    mod = _load_record_module()
    cfg = load_config("laptop")
    angles_deg = np.linspace(0.0, 90.0, 90)
    frames = []
    for i, deg in enumerate(angles_deg):
        t_s = i / 30.0
        pose = _make_pose(yaw_rad=math.radians(float(deg)), timestamp_ms=int(t_s * 1000))
        frames.append(mod.serialize_pose_frame(i, t_s, pose))

    session = {"version": 1, "width": 1280, "height": 720, "frames": frames}
    metrics = mod.evaluate_session_data(session, cfg)
    assert metrics["detected_frames"] == 90
    assert metrics["passed_90_pct"] is True
    assert metrics["stable_pct"] >= 98.0
    assert metrics["max_yaw_deg"] > 80.0
    assert Path(PROJECT_ROOT / "scripts" / "record_session.py").exists()
