"""Frame sources: webcam index, IP-camera/RTSP URL, or video file.

Design: a capture thread keeps ONLY the newest frame ("latest frame wins"), so a slow consumer
never builds up a backlog and latency stays low.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tryon.platform import capture_backends, open_kinect_capture, parse_kinect_source

log = logging.getLogger(__name__)


class FrameSource:
    """Threaded camera/video reader.

    Args:
        source: int webcam index | "http(s)://..." / "rtsp://..." URL | path to a video file.
        width, height, fps: requested capture settings (webcams only; may be ignored by the driver).
        mirror: flip horizontally ONCE here (mirror space, see docs/06).
        loop_file: restart video files at the end (for benchmarks/demos).
        depth: also deliver depth (Kinect only); other sources ignore it.
    """

    def __init__(
        self,
        source: int | str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
        loop_file: bool = True,
        depth: bool = False,
    ) -> None:
        self.source = source
        self.width, self.height, self.fps = width, height, fps
        self.mirror = mirror
        self.loop_file = loop_file
        self.use_depth = depth
        self._depth: np.ndarray | None = None
        self._cap: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._last_read_id = 0
        self._is_file = isinstance(source, str) and Path(source).exists()

    @property
    def is_file(self) -> bool:
        return self._is_file

    def _open(self) -> Any:
        kinect_idx = parse_kinect_source(self.source)
        if kinect_idx is not None:
            cap = open_kinect_capture(kinect_idx, depth=self.use_depth)
        elif isinstance(self.source, int):
            cap = None
            for backend in capture_backends():
                cap = cv2.VideoCapture(self.source, backend) if backend else cv2.VideoCapture(self.source)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                if cap.isOpened() and cap.read()[0]:
                    log.info("Webcam %s opened with backend %s", self.source, cap.getBackendName())
                    break
                cap.release()
            assert cap is not None
        else:
            cap = cv2.VideoCapture(str(self.source))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source!r}")
        return cap

    def start(self) -> None:
        if self._thread is not None:
            return
        self._cap = self._open()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="frame-source", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        assert self._cap is not None
        file_fps = self._cap.get(cv2.CAP_PROP_FPS) if self._is_file else 0.0
        frame_period = 1.0 / file_fps if file_fps and file_fps > 1 else 1.0 / max(self.fps, 1)
        next_t = time.perf_counter()
        read_depth = getattr(self._cap, "read_depth", None) if self.use_depth else None
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                if self._is_file and self.loop_file:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if self._is_file:
                    break
                time.sleep(0.01)
                continue
            depth = read_depth() if read_depth is not None else None
            if self.mirror:
                frame = cv2.flip(frame, 1)
                if depth is not None:
                    depth = cv2.flip(depth, 1)
            with self._lock:
                self._depth = depth
                self._frame = frame
                self._frame_id += 1
            if self._is_file:  # pace files like a real camera
                next_t += frame_period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    self._stop.wait(delay)
                else:
                    next_t = time.perf_counter()

    def read(self) -> tuple[int, np.ndarray] | None:
        """Return (frame_id, BGR frame) if a NEW frame arrived since the last call, else None."""
        with self._lock:
            if self._frame is None or self._frame_id == self._last_read_id:
                return None
            self._last_read_id = self._frame_id
            return self._frame_id, self._frame

    def latest_depth(self) -> np.ndarray | None:
        """Depth in millimetres for the newest frame (half its size, same view; 0 = no reading).

        None when the camera has no depth.
        """
        with self._lock:
            return self._depth

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
