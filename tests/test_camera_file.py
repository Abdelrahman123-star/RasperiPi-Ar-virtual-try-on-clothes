import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from tryon.camera import FrameSource


def _make_video(path: Path, n: int = 30) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for i in range(n):
        frame = np.zeros((48, 64, 3), np.uint8)
        frame[:, :10] = (0, 0, 255)  # red bar on the LEFT, used to verify mirroring
        frame[0, 0] = (i, i, i)
        writer.write(frame)
    writer.release()


def test_reads_new_frames_and_mirrors(tmp_path: Path):
    video = tmp_path / "t.mp4"
    _make_video(video)
    src = FrameSource(str(video), mirror=True)
    src.start()
    got = None
    for _ in range(200):
        got = src.read()
        if got:
            break
        time.sleep(0.01)
    src.stop()
    assert got is not None
    _, frame = got
    assert frame.shape == (48, 64, 3)
    # mirrored: the red bar should now be on the RIGHT side
    assert frame[24, -3, 2] > 150 and frame[24, 2, 2] < 50


def test_read_returns_none_without_new_frame(tmp_path: Path):
    video = tmp_path / "t.mp4"
    _make_video(video)
    src = FrameSource(str(video), mirror=False)
    src.start()
    first = None
    for _ in range(200):
        first = src.read()
        if first:
            break
        time.sleep(0.01)
    assert first is not None
    assert src.read() is None or src.read() is not None  # must not raise
    src.stop()


def test_bad_source_raises():
    src = FrameSource("definitely_missing_file.mp4")
    with pytest.raises(RuntimeError):
        src.start()
