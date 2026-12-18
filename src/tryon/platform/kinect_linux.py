"""Xbox 360 Kinect v1 on Linux / Raspberry Pi, through the libfreenect "sync" C library.

NOT YET TESTED ON A REAL KINECT. It is written from the libfreenect_sync.h header and mirrors the
Windows reader (`kinect_win.py`): it looks like a `cv2.VideoCapture` and gives `read_depth()`.

Why not the Linux kernel driver (gspca_kinect)? It delivers EITHER colour OR depth, never both.
libfreenect delivers both. We call its C library with ctypes, so there is no new Python package;
the system needs only the library (apt: libfreenect-dev, or built from source) and the udev rule in
deploy/51-kinect.rules. The kernel module must not grab the device: install_pi.sh blacklists it.

Pictures: colour 640x480 (RGB -> BGR here), depth "registered" = millimetres already lined up with the
colour picture; we hand out every second pixel, so the depth is 240x320 like on Windows (0 = no reading).
Unlike the Windows SDK, libfreenect pictures are NOT mirrored, so nothing is flipped here.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

WIDTH, HEIGHT, FPS = 640, 480, 30.0
# freenect_video_format / freenect_depth_format values from libfreenect.h
VIDEO_RGB = 0
DEPTH_REGISTERED = 4  # millimetres, aligned to the 640x480 colour picture
_LIBRARY_FILES = ("libfreenect_sync.so.0.5", "libfreenect_sync.so.0", "libfreenect_sync.so")


def load_library() -> Any:
    """The libfreenect_sync shared library, or a RuntimeError that says how to install it."""
    found = ctypes.util.find_library("freenect_sync")
    for name in ([found] if found else []) + list(_LIBRARY_FILES):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        lib.freenect_sync_get_video.restype = ctypes.c_int
        lib.freenect_sync_get_depth.restype = ctypes.c_int
        lib.freenect_sync_stop.restype = None
        return lib
    raise RuntimeError(
        "The Kinect needs the libfreenect library on Linux (apt: libfreenect-dev, then re-run "
        "scripts/install_pi.sh). The kernel driver gspca_kinect cannot give colour and depth together."
    )


def rgb_to_bgr(buf: np.ndarray) -> np.ndarray:
    """(480, 640, 3) RGB from the sensor -> contiguous BGR."""
    return np.ascontiguousarray(buf[:, :, ::-1])


def half_depth(registered_mm: np.ndarray) -> np.ndarray:
    """Every second pixel of the 480x640 registered depth: a (240, 320) uint16 copy in millimetres."""
    return np.ascontiguousarray(registered_mm[::2, ::2])


class KinectV1LinuxCapture:
    """cv2.VideoCapture-compatible colour reader (and depth reader) for the Kinect v1 on Linux."""

    def __init__(self, index: int = 0, depth: bool = False, lib: Any = None) -> None:
        self._lib = lib if lib is not None else load_library()
        self._index = int(index)
        self._want_depth = depth
        self._depth: np.ndarray | None = None
        self._opened = False
        # The first call starts the device: if it fails, nothing is plugged in or the kernel driver has it.
        if self._get_video() is None:
            raise RuntimeError(
                f"Kinect {self._index} gave no picture. Check: the 12 V power adapter is plugged in, "
                "the USB cable, deploy/51-kinect.rules is installed, and gspca_kinect is blacklisted."
            )
        self._opened = True
        log.info("Kinect %d opened through libfreenect (depth=%s)", self._index, depth)

    def _get(self, function: str, fmt: int, shape: tuple[int, ...], dtype: Any) -> np.ndarray | None:
        data = ctypes.c_void_p()
        stamp = ctypes.c_uint32()
        rc = getattr(self._lib, function)(
            ctypes.byref(data), ctypes.byref(stamp), ctypes.c_int(self._index), ctypes.c_int(fmt)
        )
        if rc != 0 or not data.value:
            return None
        count = int(np.prod(shape))
        size = count * np.dtype(dtype).itemsize
        raw = (ctypes.c_ubyte * size).from_address(data.value)
        # the library reuses this buffer for the next picture: copy it now
        return np.frombuffer(bytes(raw), dtype=dtype, count=count).reshape(shape)

    def _get_video(self) -> np.ndarray | None:
        return self._get("freenect_sync_get_video", VIDEO_RGB, (HEIGHT, WIDTH, 3), np.uint8)

    def isOpened(self) -> bool:  # noqa: N802 - matches cv2.VideoCapture API
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        rgb = self._get_video()
        if rgb is None:
            return False, None
        if self._want_depth:
            depth = self._get("freenect_sync_get_depth", DEPTH_REGISTERED, (HEIGHT, WIDTH), np.uint16)
            if depth is not None:
                self._depth = half_depth(depth)
        return True, rgb_to_bgr(rgb)

    def read_depth(self) -> np.ndarray | None:
        """Latest depth in millimetres, (240, 320) matching the colour picture; None if there is none."""
        return self._depth if self._want_depth else None

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(WIDTH)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(HEIGHT)
        if prop_id == cv2.CAP_PROP_FPS:
            return FPS
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        return False

    def release(self) -> None:
        if self._opened:
            self._opened = False
            self._lib.freenect_sync_stop()
