"""Platform-specific helpers. This is the ONLY package allowed to contain OS-specific code."""

from __future__ import annotations

import platform
import sys
from pathlib import Path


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
