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
