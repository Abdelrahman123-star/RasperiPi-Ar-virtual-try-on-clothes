"""Platform-specific helpers. This is the ONLY package allowed to contain OS-specific code."""

from __future__ import annotations

import contextlib
import os
import platform
import subprocess
import sys
import time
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


_HEALTH_CACHE: tuple[float, tuple[float | None, str]] = (-1e9, (None, ""))


def cpu_health() -> tuple[float | None, str]:
    """(CPU temperature in C, or None) and a text about throttling ("" = fine). Pi only, else (None, "").

    Two tiny file reads, cached for 2 s, so it is safe to ask from the interface.
    """
    global _HEALTH_CACHE
    now = time.monotonic()
    if now - _HEALTH_CACHE[0] < 2.0:
        return _HEALTH_CACHE[1]
    temp: float | None = None
    problems: list[str] = []
    if is_raspberry_pi():
        with contextlib.suppress(OSError, ValueError):
            temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
        with contextlib.suppress(OSError, ValueError):
            bits = int(Path("/sys/devices/platform/soc/soc:firmware/get_throttled").read_text().strip(), 0)
            # bit 0 under-voltage, 1 frequency capped, 2 throttled, 3 soft temperature limit
            for bit, name in (
                (0, "weak power supply"),
                (1, "speed capped"),
                (2, "throttled"),
                (3, "too hot"),
            ):
                if bits & (1 << bit):
                    problems.append(name)
    _HEALTH_CACHE = (now, (temp, ", ".join(problems)))
    return _HEALTH_CACHE[1]


def machine_name() -> str:
    if is_raspberry_pi():
        return "Pi"
    return f"{platform.system()} {platform.machine()}"


def capture_backends() -> list[int | None]:
    """OpenCV webcam backends to try in order (None = OpenCV's default).

    Windows: Media Foundation first (measured 2026-12-08 on the HP ZBook webcam at 1280x720:
    30.5 FPS, opens in 1.1 s) and DirectShow as fallback (20.2 FPS, 2.6 s). See D-025.
    """
    if is_windows():
        import cv2

        return [cv2.CAP_MSMF, cv2.CAP_DSHOW]
    return [None]


def default_capture_backend() -> int | None:
    """First-choice OpenCV backend for webcams, or None for OpenCV's default."""
    return capture_backends()[0]


def process_rss_bytes() -> int | None:
    """Resident memory of this process in bytes (Windows psapi or Linux /proc), or None if unknown."""
    if is_windows():
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
        return None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def popen_low_priority(args: list[str], **kwargs: object) -> subprocess.Popen:
    """Start a background worker process at lower CPU priority than the mirror.

    Windows: BELOW_NORMAL_PRIORITY_CLASS at creation. Linux / Pi: niceness +10 right after start
    (os.setpriority on the child; avoids preexec_fn, which is unsafe with threads)."""
    if is_windows():
        flags = int(kwargs.pop("creationflags", 0) or 0) | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        return subprocess.Popen(args, creationflags=flags, **kwargs)  # type: ignore[arg-type]
    proc = subprocess.Popen(args, **kwargs)  # type: ignore[arg-type]
    with contextlib.suppress(OSError, AttributeError):  # else it still works, at normal priority
        os.setpriority(os.PRIO_PROCESS, proc.pid, 10)
    return proc


def open_kinect_capture(index: int = 0, depth: bool = False) -> Any:
    """Open an Xbox 360 Kinect (v1) colour (and optionally depth) capture on Windows.

    On Raspberry Pi OS / Linux, the kernel ``gspca_kinect`` driver exposes the
    Kinect v1 as a regular ``/dev/videoX`` webcam, so pass an integer index
    (e.g. ``--source 0``) instead.
    """
    if not is_windows():
        raise RuntimeError(
            "The 'kinect' source uses Windows Kinect10.dll. On Raspberry Pi / Linux, "
            "use the built-in gspca_kinect driver with a webcam index (e.g. --source 0)."
        )
    return KinectV1Capture(index=index, depth=depth)


__all__ = [
    "KinectV1Capture",
    "capture_backends",
    "cpu_health",
    "default_capture_backend",
    "is_raspberry_pi",
    "is_windows",
    "machine_name",
    "open_kinect_capture",
    "parse_kinect_source",
    "popen_low_priority",
    "process_rss_bytes",
]
