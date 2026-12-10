"""Windows-only Xbox 360 Kinect (v1) RGB capture via Microsoft Kinect10.dll.

Uses Python's built-in ``ctypes`` to call the Kinect for Windows SDK v1.8 COM
interface (``INuiSensor``) with zero external Python dependencies.

On Raspberry Pi OS / Linux, the kernel ``gspca_kinect`` driver exposes the
Xbox 360 Kinect RGB camera directly as a standard ``/dev/videoX`` webcam, so
this module is only used on Windows when ``camera.source`` is ``"kinect"`` or
``"kinect:<index>"``.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

_NUI_INITIALIZE_FLAG_USES_COLOR = 0x00000002
_NUI_IMAGE_TYPE_COLOR = 1
_NUI_IMAGE_RESOLUTION_640X480 = 2
_KINECT_WIDTH = 640
_KINECT_HEIGHT = 480
_KINECT_FPS = 30.0
_KINECT_DLL_PATH = Path(r"C:\Windows\System32\Kinect10.dll")

# INuiSensor COM vtable indices (Kinect for Windows SDK v1.8, NuiSensor.h)
_VTBL_RELEASE = 2
_VTBL_NUI_INITIALIZE = 3
_VTBL_NUI_SHUTDOWN = 4
_VTBL_NUI_IMAGE_STREAM_OPEN = 6
_VTBL_NUI_IMAGE_STREAM_GET_NEXT_FRAME = 9
_VTBL_NUI_IMAGE_STREAM_RELEASE_FRAME = 10

# INuiFrameTexture COM vtable indices
_VTBL_TEX_LOCK_RECT = 5
_VTBL_TEX_UNLOCK_RECT = 7


def parse_kinect_source(source: object) -> int | None:
    """Parse ``'kinect'`` or ``'kinect:<index>'`` into a sensor index, else None."""
    if not isinstance(source, str):
        return None
    text = source.strip().lower()
    if text == "kinect":
        return 0
    if text.startswith("kinect:"):
        idx_str = text.split(":", 1)[1].strip()
        if idx_str.isdigit():
            return int(idx_str)
        raise ValueError(f"Invalid Kinect source {source!r}; expected 'kinect' or 'kinect:<int>'")
    return None


def bgra_buffer_to_bgr(
    buf: bytes | bytearray | memoryview,
    width: int = _KINECT_WIDTH,
    height: int = _KINECT_HEIGHT,
) -> np.ndarray:
    """Convert a Kinect BGRA color buffer into a contiguous BGR uint8 image."""
    expected = width * height * 4
    if len(buf) < expected:
        raise ValueError(f"Kinect frame buffer too small: got {len(buf)} bytes, expected >= {expected}")
    bgra = np.frombuffer(buf, dtype=np.uint8, count=expected).reshape((height, width, 4))
    return np.ascontiguousarray(bgra[:, :, :3])


class _NuiImageViewArea(ctypes.Structure):
    _fields_ = [
        ("digital_zoom", ctypes.c_int),
        ("center_x", ctypes.c_long),
        ("center_y", ctypes.c_long),
    ]


class _NuiImageFrame(ctypes.Structure):
    _fields_ = [
        ("time_stamp", ctypes.c_int64),
        ("frame_number", ctypes.c_uint32),
        ("image_type", ctypes.c_int),
        ("resolution", ctypes.c_int),
        ("frame_texture", ctypes.c_void_p),
        ("frame_flags", ctypes.c_uint32),
        ("view_area", _NuiImageViewArea),
    ]


class _NuiLockedRect(ctypes.Structure):
    _fields_ = [
        ("pitch", ctypes.c_int),
        ("size", ctypes.c_int),
        ("bits", ctypes.c_void_p),
    ]


def _vtable_call(
    obj: ctypes.c_void_p,
    index: int,
    restype: Any,
    *argtypes: Any,
) -> Any:
    """Bind a COM interface method by vtable index using the Windows stdcall convention."""
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    func_type = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
    fn = func_type(restype, ctypes.c_void_p, *argtypes)(vtbl[index])
    return lambda *args: fn(obj, *args)


class KinectV1Capture:
    """cv2.VideoCapture-compatible RGB reader for Xbox 360 Kinect on Windows."""

    def __init__(self, index: int = 0, timeout_ms: int = 100) -> None:
        if not sys.platform.startswith("win"):
            raise RuntimeError(
                "KinectV1Capture is Windows-only. On Raspberry Pi / Linux, use the built-in "
                "gspca_kinect kernel driver with a normal webcam index (e.g. --source 0)."
            )
        if not _KINECT_DLL_PATH.exists():
            raise RuntimeError(
                f"Kinect10.dll not found at {_KINECT_DLL_PATH}. "
                "Install Microsoft Kinect for Windows SDK v1.8 first."
            )

        self._index = index
        self._timeout_ms = max(int(timeout_ms), 1)
        self._dll = ctypes.WinDLL(str(_KINECT_DLL_PATH))
        self._sensor = ctypes.c_void_p()
        self._stream = ctypes.c_void_p()
        self._initialized = False
        self._opened = False

        self._open_sensor()

    def _open_sensor(self) -> None:
        count = ctypes.c_int(0)
        hr = self._dll.NuiGetSensorCount(ctypes.byref(count))
        if hr != 0 or count.value <= self._index:
            raise RuntimeError(
                f"Xbox 360 Kinect sensor index {self._index} not found "
                f"(detected={count.value}, hr=0x{hr & 0xFFFFFFFF:08X})."
            )

        hr = self._dll.NuiCreateSensorByIndex(self._index, ctypes.byref(self._sensor))
        if hr != 0 or not self._sensor.value:
            raise RuntimeError(f"NuiCreateSensorByIndex({self._index}) failed (hr=0x{hr & 0xFFFFFFFF:08X}).")

        hr = _vtable_call(self._sensor, _VTBL_NUI_INITIALIZE, ctypes.c_long, ctypes.c_uint32)(
            _NUI_INITIALIZE_FLAG_USES_COLOR
        )
        if hr != 0:
            self._release_com()
            raise RuntimeError(
                f"NuiInitialize failed (hr=0x{hr & 0xFFFFFFFF:08X}). "
                "Ensure Kinect for Windows SDK v1.8 is installed and the Kinect power adapter is plugged in."
            )
        self._initialized = True

        hr = _vtable_call(
            self._sensor,
            _VTBL_NUI_IMAGE_STREAM_OPEN,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _NUI_IMAGE_TYPE_COLOR,
            _NUI_IMAGE_RESOLUTION_640X480,
            0,
            2,
            None,
            ctypes.byref(self._stream),
        )
        if hr != 0 or not self._stream.value:
            self._release_com()
            raise RuntimeError(f"NuiImageStreamOpen(color 640x480) failed (hr=0x{hr & 0xFFFFFFFF:08X}).")

        self._opened = True
        log.info("Opened Xbox 360 Kinect v1 sensor %d (640x480 RGB via Kinect10.dll)", self._index)

    def isOpened(self) -> bool:  # noqa: N802 - matches cv2.VideoCapture API
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None

        frame = _NuiImageFrame()
        hr = _vtable_call(
            self._sensor,
            _VTBL_NUI_IMAGE_STREAM_GET_NEXT_FRAME,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_NuiImageFrame),
        )(self._stream, self._timeout_ms, ctypes.byref(frame))
        if hr != 0 or not frame.frame_texture:
            return False, None

        tex = ctypes.c_void_p(frame.frame_texture)
        locked = _NuiLockedRect()
        try:
            hr_lock = _vtable_call(
                tex,
                _VTBL_TEX_LOCK_RECT,
                ctypes.c_long,
                ctypes.c_uint,
                ctypes.POINTER(_NuiLockedRect),
                ctypes.c_void_p,
                ctypes.c_uint32,
            )(0, ctypes.byref(locked), None, 0)
            if hr_lock != 0 or not locked.bits or locked.size <= 0:
                return False, None
            try:
                raw = (ctypes.c_ubyte * locked.size).from_address(locked.bits)
                bgr = bgra_buffer_to_bgr(memoryview(raw), _KINECT_WIDTH, _KINECT_HEIGHT)
                return True, bgr
            finally:
                _vtable_call(tex, _VTBL_TEX_UNLOCK_RECT, ctypes.c_long, ctypes.c_uint)(0)
        finally:
            _vtable_call(
                self._sensor,
                _VTBL_NUI_IMAGE_STREAM_RELEASE_FRAME,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(_NuiImageFrame),
            )(self._stream, ctypes.byref(frame))

    def get(self, prop_id: int) -> float:
        import cv2

        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(_KINECT_WIDTH)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(_KINECT_HEIGHT)
        if prop_id == cv2.CAP_PROP_FPS:
            return _KINECT_FPS
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        del prop_id, value
        return False

    def _release_com(self) -> None:
        if self._sensor.value:
            if self._initialized:
                try:
                    _vtable_call(self._sensor, _VTBL_NUI_SHUTDOWN, None)()
                except Exception:  # noqa: BLE001 - best-effort shutdown
                    log.debug("Kinect NuiShutdown raised during release", exc_info=True)
                self._initialized = False
            try:
                _vtable_call(self._sensor, _VTBL_RELEASE, ctypes.c_ulong)()
            except Exception:  # noqa: BLE001 - best-effort COM release
                log.debug("Kinect COM Release raised during release", exc_info=True)
            self._sensor = ctypes.c_void_p()
        self._stream = ctypes.c_void_p()

    def release(self) -> None:
        self._opened = False
        self._release_com()
