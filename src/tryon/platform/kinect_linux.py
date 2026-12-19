"""Xbox 360 Kinect v1 on Linux / Raspberry Pi, through libfreenect (camera-only).

Why libfreenect.so instead of libfreenect_sync.so?
On Kinect Model 1473 (045e:02ad / 02ae), Microsoft routed the tilt motor through the
audio chip. ``libfreenect_sync`` always requests Motor + Camera, which prints
``Could not open audio: -1`` and hangs without proprietary audio firmware. Calling
``libfreenect.so`` directly with ``freenect_select_subdevices(ctx, FREENECT_DEVICE_CAMERA)``
opens ONLY the camera subdevice (which delivers BOTH RGB colour and registered Depth)
and skips motor/audio completely.

Pictures: colour 640x480 (RGB -> BGR here), depth "registered" = millimetres already lined up with the
colour picture; we hand out every second pixel, so the depth is 240x320 like on Windows (0 = no reading).
Unlike the Windows SDK, libfreenect pictures are NOT mirrored, so nothing is flipped here.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import time
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)

WIDTH, HEIGHT, FPS = 640, 480, 30.0
# Constants from libfreenect.h
DEVICE_CAMERA = 0x02  # FREENECT_DEVICE_CAMERA (RGB + Depth; skips motor & audio)
RESOLUTION_MEDIUM = 1  # 640x480
VIDEO_RGB = 0  # FREENECT_VIDEO_RGB
DEPTH_REGISTERED = 4  # millimetres, aligned to the 640x480 colour picture
_LIBRARY_FILES = ("libfreenect.so.0.5", "libfreenect.so.0", "libfreenect.so")

_FRAME_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)


class _TimeVal(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_long)]


class _FreenectFrameMode(ctypes.Structure):
    _fields_ = [
        ("reserved", ctypes.c_uint32),
        ("resolution", ctypes.c_int32),
        ("format", ctypes.c_int32),
        ("bytes", ctypes.c_int32),
        ("width", ctypes.c_int16),
        ("height", ctypes.c_int16),
        ("data_bits_per_pixel", ctypes.c_int8),
        ("padding_bits_per_pixel", ctypes.c_int8),
        ("framerate", ctypes.c_int8),
        ("is_valid", ctypes.c_int8),
    ]


def _configure_library(lib: Any) -> Any:
    """Attach ctypes argtypes/restypes for the libfreenect C functions we call."""
    lib.freenect_init.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    lib.freenect_init.restype = ctypes.c_int
    lib.freenect_shutdown.argtypes = [ctypes.c_void_p]
    lib.freenect_shutdown.restype = ctypes.c_int
    lib.freenect_select_subdevices.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.freenect_select_subdevices.restype = None
    lib.freenect_num_devices.argtypes = [ctypes.c_void_p]
    lib.freenect_num_devices.restype = ctypes.c_int
    lib.freenect_open_device.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
    lib.freenect_open_device.restype = ctypes.c_int
    lib.freenect_close_device.argtypes = [ctypes.c_void_p]
    lib.freenect_close_device.restype = ctypes.c_int
    lib.freenect_find_video_mode.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.freenect_find_video_mode.restype = _FreenectFrameMode
    lib.freenect_find_depth_mode.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.freenect_find_depth_mode.restype = _FreenectFrameMode
    lib.freenect_set_video_mode.argtypes = [ctypes.c_void_p, _FreenectFrameMode]
    lib.freenect_set_video_mode.restype = ctypes.c_int
    lib.freenect_set_depth_mode.argtypes = [ctypes.c_void_p, _FreenectFrameMode]
    lib.freenect_set_depth_mode.restype = ctypes.c_int
    lib.freenect_set_video_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.freenect_set_video_buffer.restype = ctypes.c_int
    lib.freenect_set_depth_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.freenect_set_depth_buffer.restype = ctypes.c_int
    lib.freenect_set_video_callback.argtypes = [ctypes.c_void_p, _FRAME_CALLBACK]
    lib.freenect_set_video_callback.restype = None
    lib.freenect_set_depth_callback.argtypes = [ctypes.c_void_p, _FRAME_CALLBACK]
    lib.freenect_set_depth_callback.restype = None
    lib.freenect_start_video.argtypes = [ctypes.c_void_p]
    lib.freenect_start_video.restype = ctypes.c_int
    lib.freenect_start_depth.argtypes = [ctypes.c_void_p]
    lib.freenect_start_depth.restype = ctypes.c_int
    lib.freenect_stop_video.argtypes = [ctypes.c_void_p]
    lib.freenect_stop_video.restype = ctypes.c_int
    lib.freenect_stop_depth.argtypes = [ctypes.c_void_p]
    lib.freenect_stop_depth.restype = ctypes.c_int
    lib.freenect_process_events_timeout.argtypes = [ctypes.c_void_p, ctypes.POINTER(_TimeVal)]
    lib.freenect_process_events_timeout.restype = ctypes.c_int
    return lib


def load_library() -> Any:
    """The libfreenect shared library, or a RuntimeError that says how to install it."""
    found = ctypes.util.find_library("freenect")
    for name in ([found] if found else []) + list(_LIBRARY_FILES):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        return _configure_library(lib)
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
    """cv2.VideoCapture-compatible colour reader (and depth reader) for Kinect v1 on Linux."""

    def __init__(self, index: int = 0, depth: bool = False, lib: Any = None) -> None:
        self._lib = lib if lib is not None else load_library()
        self._index = int(index)
        self._want_depth = bool(depth)
        self._ctx = ctypes.c_void_p()
        self._dev = ctypes.c_void_p()
        self._video_started = False
        self._depth_started = False
        self._opened = False

        self._rgb_buf = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self._depth_buf = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
        self._video_ready = False
        self._depth_ready = False
        self._depth: np.ndarray | None = None

        # Keep strong references to callbacks so GC cannot collect them while streaming.
        self._video_cb = _FRAME_CALLBACK(self._on_video)
        self._depth_cb = _FRAME_CALLBACK(self._on_depth)

        try:
            self._open_device()
        except Exception:
            self.release()
            raise

    def _on_video(self, _dev: Any, _data: Any, _timestamp: int) -> None:
        self._video_ready = True

    def _on_depth(self, _dev: Any, _data: Any, _timestamp: int) -> None:
        self._depth_ready = True

    def _open_device(self) -> None:
        if self._lib.freenect_init(ctypes.byref(self._ctx), None) < 0 or not self._ctx.value:
            raise RuntimeError("freenect_init failed while opening the Xbox 360 Kinect.")

        # Camera-only avoids Model 1473 audio/motor firmware hangs.
        self._lib.freenect_select_subdevices(self._ctx, DEVICE_CAMERA)
        count = int(self._lib.freenect_num_devices(self._ctx))
        if count <= self._index:
            raise RuntimeError(
                f"Kinect {self._index} not found (detected={count}). Check: the 12 V power adapter is "
                "plugged in, the USB cable, deploy/51-kinect.rules is installed, and gspca_kinect "
                "is blacklisted."
            )
        if self._lib.freenect_open_device(self._ctx, ctypes.byref(self._dev), self._index) < 0:
            raise RuntimeError(
                f"Kinect {self._index} could not be opened. Check: the 12 V power adapter is plugged in, "
                "deploy/51-kinect.rules is installed, and gspca_kinect is blacklisted."
            )

        vmode = self._lib.freenect_find_video_mode(RESOLUTION_MEDIUM, VIDEO_RGB)
        if self._lib.freenect_set_video_mode(self._dev, vmode) < 0:
            raise RuntimeError("freenect_set_video_mode(640x480 RGB) failed.")
        self._lib.freenect_set_video_buffer(self._dev, self._rgb_buf.ctypes.data)
        self._lib.freenect_set_video_callback(self._dev, self._video_cb)
        if self._lib.freenect_start_video(self._dev) < 0:
            raise RuntimeError("freenect_start_video failed.")
        self._video_started = True

        if self._want_depth:
            dmode = self._lib.freenect_find_depth_mode(RESOLUTION_MEDIUM, DEPTH_REGISTERED)
            if self._lib.freenect_set_depth_mode(self._dev, dmode) < 0:
                raise RuntimeError("freenect_set_depth_mode(640x480 REGISTERED) failed.")
            self._lib.freenect_set_depth_buffer(self._dev, self._depth_buf.ctypes.data)
            self._lib.freenect_set_depth_callback(self._dev, self._depth_cb)
            if self._lib.freenect_start_depth(self._dev) < 0:
                raise RuntimeError("freenect_start_depth failed.")
            self._depth_started = True

        self._opened = True
        if not self._pump_for_video(timeout_s=3.0):
            raise RuntimeError(
                f"Kinect {self._index} gave no picture. Check: the 12 V power adapter is plugged in, "
                "the USB cable, deploy/51-kinect.rules is installed, and gspca_kinect is blacklisted."
            )
        log.info("Kinect %d opened through libfreenect camera-only (depth=%s)", self._index, self._want_depth)

    def _pump_for_video(self, timeout_s: float = 0.25) -> bool:
        """Pump libfreenect USB events until a new RGB frame arrives or timeout expires."""
        self._video_ready = False
        deadline = time.monotonic() + timeout_s
        tv = _TimeVal(0, 50_000)  # 50 ms poll slice so stop() stays responsive
        while self._opened and not self._video_ready:
            rc = self._lib.freenect_process_events_timeout(self._ctx, ctypes.byref(tv))
            if rc < 0:
                return False
            if self._depth_ready and self._want_depth:
                self._depth = half_depth(self._depth_buf)
                self._depth_ready = False
            if time.monotonic() >= deadline:
                break
        if self._depth_ready and self._want_depth:
            self._depth = half_depth(self._depth_buf)
            self._depth_ready = False
        return self._video_ready

    def isOpened(self) -> bool:  # noqa: N802 - matches cv2.VideoCapture API
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        if not self._pump_for_video(timeout_s=0.25):
            return False, None
        return True, rgb_to_bgr(self._rgb_buf)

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
        del prop_id, value
        return False

    def release(self) -> None:
        self._opened = False
        if self._dev.value:
            if self._depth_started:
                self._lib.freenect_stop_depth(self._dev)
                self._depth_started = False
            if self._video_started:
                self._lib.freenect_stop_video(self._dev)
                self._video_started = False
            self._lib.freenect_close_device(self._dev)
            self._dev = ctypes.c_void_p()
        if self._ctx.value:
            self._lib.freenect_shutdown(self._ctx)
            self._ctx = ctypes.c_void_p()
