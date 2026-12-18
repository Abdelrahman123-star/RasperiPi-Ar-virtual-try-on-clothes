"""Hardware-free unit tests for Xbox 360 Kinect (v1) source integration."""

from __future__ import annotations

import numpy as np
import pytest

from tryon.camera import FrameSource
from tryon.platform import open_kinect_capture, parse_kinect_source
from tryon.platform.kinect_win import bgra_buffer_to_bgr


def test_parse_kinect_source_variants() -> None:
    assert parse_kinect_source("kinect") == 0
    assert parse_kinect_source("KINECT") == 0
    assert parse_kinect_source("kinect:0") == 0
    assert parse_kinect_source("kinect:2") == 2
    assert parse_kinect_source("  Kinect : 1 ") is None or parse_kinect_source("kinect: 1") == 1
    assert parse_kinect_source(0) is None
    assert parse_kinect_source("http://192.168.1.5:8080/video") is None
    assert parse_kinect_source("assets/test_videos/walk.mp4") is None
    with pytest.raises(ValueError, match="Invalid Kinect source"):
        parse_kinect_source("kinect:abc")


def test_bgra_buffer_to_bgr_channel_order_and_contiguity() -> None:
    bgra = np.zeros((2, 3, 4), dtype=np.uint8)
    bgra[0, 0] = [10, 20, 30, 255]  # B=10, G=20, R=30, A=255
    bgra[1, 2] = [100, 150, 200, 0]
    bgr = bgra_buffer_to_bgr(bgra.tobytes(), width=3, height=2)
    assert bgr.shape == (2, 3, 3)
    assert bgr.dtype == np.uint8
    assert bgr.flags["C_CONTIGUOUS"]
    assert tuple(bgr[0, 0]) == (10, 20, 30)
    assert tuple(bgr[1, 2]) == (100, 150, 200)


def test_bgra_buffer_to_bgr_rejects_short_buffer() -> None:
    with pytest.raises(ValueError, match="too small"):
        bgra_buffer_to_bgr(b"\x00" * 10, width=3, height=2)


def _no_library():
    raise RuntimeError("The Kinect needs the libfreenect library on Linux")


def test_open_kinect_capture_non_windows_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tryon.platform.is_windows", lambda: False)
    monkeypatch.setattr("tryon.platform.kinect_linux.load_library", _no_library)
    with pytest.raises(RuntimeError, match="libfreenect"):
        open_kinect_capture(0)


def test_frame_source_routes_kinect_to_platform_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_indices: list[int] = []

    class _DummyCapture:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            return True, np.zeros((4, 6, 3), dtype=np.uint8)

        def get(self, _prop: int) -> float:
            return 30.0

        def release(self) -> None:
            self.released = True

    dummy = _DummyCapture()

    def _fake_open(index: int, depth: bool = False) -> _DummyCapture:
        captured_indices.append(index)
        return dummy

    monkeypatch.setattr("tryon.camera.open_kinect_capture", _fake_open)
    src = FrameSource("kinect:1", mirror=False)
    cap = src._open()
    assert cap is dummy
    assert captured_indices == [1]


def test_kinect_frames_are_unmirrored_like_a_webcam(monkeypatch: pytest.MonkeyPatch) -> None:
    """The driver's picture is mirrored; FrameSource adds the only mirror flip, so read() undoes it."""
    from tryon.platform.kinect_win import KinectV1Capture

    driver = np.zeros((4, 6, 3), np.uint8)
    driver[:, 0] = 255  # bright column on the driver's left
    cap = KinectV1Capture.__new__(KinectV1Capture)
    cap._opened, cap._want_depth, cap._stream, cap._timeout_ms = True, False, None, 0
    monkeypatch.setattr(cap, "_next_frame", lambda *_: driver.copy())
    monkeypatch.setattr(cap, "release", lambda: None)
    ok, frame = cap.read()
    assert ok and frame is not None
    assert frame[:, -1].min() == 255
    assert frame[:, :-1].max() == 0


class _FakeFreenect:
    """Stands in for libfreenect_sync.so: hands out a known picture through the same C-style calls."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.stopped = False
        self.rgb = np.zeros((480, 640, 3), np.uint8)
        self.rgb[:, :, 0] = 200  # red channel (the sensor delivers RGB)
        self.depth = (np.arange(480 * 640, dtype=np.uint32) % 3000).astype(np.uint16).reshape(480, 640)
        self.freenect_sync_get_video = self._call(self.rgb)
        self.freenect_sync_get_depth = self._call(self.depth)

    def _call(self, array: np.ndarray):
        def get(data, stamp, index, fmt):
            if self.fail:
                return -1

            data._obj.value = array.ctypes.data
            return 0

        return get

    def freenect_sync_stop(self) -> None:
        self.stopped = True


def test_linux_kinect_gives_bgr_colour_and_half_size_depth() -> None:
    from tryon.platform.kinect_linux import KinectV1LinuxCapture

    lib = _FakeFreenect()
    cap = KinectV1LinuxCapture(0, depth=True, lib=lib)
    ok, frame = cap.read()
    assert ok and frame.shape == (480, 640, 3)
    assert frame[0, 0, 2] == 200 and frame[0, 0, 0] == 0  # RGB became BGR
    depth = cap.read_depth()
    assert depth.shape == (240, 320) and depth.dtype == np.uint16
    assert depth[3, 5] == lib.depth[6, 10]  # every second pixel, same view
    cap.release()
    assert lib.stopped and not cap.isOpened()


def test_linux_kinect_without_depth_gives_no_depth_and_a_dead_sensor_is_explained() -> None:
    from tryon.platform.kinect_linux import KinectV1LinuxCapture

    cap = KinectV1LinuxCapture(0, depth=False, lib=_FakeFreenect())
    cap.read()
    assert cap.read_depth() is None
    with pytest.raises(RuntimeError, match="12 V"):
        KinectV1LinuxCapture(0, lib=_FakeFreenect(fail=True))
