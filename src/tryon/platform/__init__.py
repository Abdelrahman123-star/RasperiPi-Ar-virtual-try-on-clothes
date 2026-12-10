"""Platform-specific helpers. This is the ONLY package allowed to contain OS-specific code."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any

from tryon.platform.kinect_win import KinectV1Capture, parse_kinect_source


def is_windows() -> bool:
    return sys.platform.startswith("win")


def is_raspberry_pi() -> bool:
    """Best-effort Raspberry Pi detection (Linux only)."""
    if not sys.platform.startswith("linux"):
        return False
    model = Path("/proc/device-tree/model")
    try:
        return "raspberry pi" in model.read_text(errors="ignore").lower()
    except OSError:
        return False


def machine_name() -> str:
    if is_raspberry_pi():
        return "Pi"
    return f"{platform.system()} {platform.machine()}"


def default_capture_backend() -> int | None:
    """OpenCV backend constant to use for webcams, or None for OpenCV's default."""
    if is_windows():
        import cv2

        return cv2.CAP_DSHOW
    return None


def open_kinect_capture(index: int = 0) -> Any:
    """Open an Xbox 360 Kinect (v1) RGB capture on Windows.

    On Raspberry Pi OS / Linux, the kernel ``gspca_kinect`` driver exposes the
    Kinect v1 as a regular ``/dev/videoX`` webcam, so pass an integer index
    (e.g. ``--source 0``) instead.
    """
    if not is_windows():
        raise RuntimeError(
            "The 'kinect' source uses Windows Kinect10.dll. On Raspberry Pi / Linux, "
            "use the built-in gspca_kinect driver with a webcam index (e.g. --source 0)."
        )
    return KinectV1Capture(index=index)


__all__ = [
    "KinectV1Capture",
    "default_capture_backend",
    "is_raspberry_pi",
    "is_windows",
    "machine_name",
    "open_kinect_capture",
    "parse_kinect_source",
]
