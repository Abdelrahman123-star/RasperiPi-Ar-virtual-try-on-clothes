"""The pose inference thread: always works on the newest camera frame, never queues old ones."""

from __future__ import annotations

import collections
import logging
import threading
import time

import cv2
import numpy as np

from tryon.body import BodyModel, BodyProfile, BodyState, predict_body_state
from tryon.pose import PoseTracker, compute_inference_size
from tryon.segmentation import SegmentationPipeline

log = logging.getLogger(__name__)


class InferenceWorker:
    """Dedicated background thread that runs pose tracking on the newest available frame."""

    def __init__(
        self,
        tracker: PoseTracker,
        body_model: BodyModel,
        inference_width: int = 256,
        max_prediction_s: float = 0.045,
        segmentation: SegmentationPipeline | None = None,
    ) -> None:
        self._tracker = tracker
        self.segmentation = segmentation
        self._body = body_model
        self._inference_width = inference_width
        self._max_prediction_s = max_prediction_s
        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._stop = threading.Event()
        self._pending: tuple[int, np.ndarray, float] | None = None
        self._prev_state: BodyState | None = None
        self._state: BodyState | None = None
        self._infer_ms: collections.deque[float] = collections.deque(maxlen=120)
        self._pose_times: collections.deque[float] = collections.deque(maxlen=60)
        self._reset_requested = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        if self.segmentation is not None:
            self.segmentation.start()
        self._thread = threading.Thread(target=self._run, name="pose-inference", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._new_frame.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.segmentation is not None:
            self.segmentation.close()

    def submit(self, frame_id: int, frame_bgr: np.ndarray, t_s: float) -> None:
        """Overwrite the pending slot with the latest BGR frame (non-blocking)."""
        with self._lock:
            self._pending = (frame_id, frame_bgr, t_s)
        self._new_frame.set()

    def request_reset(self) -> None:
        """Ask the inference thread to reset smoothing filters on the next cycle."""
        with self._lock:
            self._reset_requested = True

    def set_profile(self, profile: BodyProfile) -> None:
        """Update the calibrated body profile used for depth scaling."""
        with self._lock:
            self._body.profile = profile

    def latest(self, now_s: float | None = None) -> tuple[BodyState | None, float, float, float]:
        """Return (latest or predicted BodyState, pose_fps, p50_ms, p95_ms)."""
        with self._lock:
            prev_state = self._prev_state
            state = self._state
            ms = list(self._infer_ms)
            ts = list(self._pose_times)
        if now_s is not None and state is not None:
            state = predict_body_state(prev_state, state, now_s, max_lead_s=self._max_prediction_s)
        fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) >= 2 and ts[-1] > ts[0] else 0.0
        if not ms:
            return state, fps, 0.0, 0.0
        ms_sorted = sorted(ms)
        p50 = ms_sorted[len(ms_sorted) // 2]
        p95 = ms_sorted[int(0.95 * (len(ms_sorted) - 1))]
        return state, fps, p50, p95

    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._new_frame.wait(timeout=0.05):
                continue
            self._new_frame.clear()
            with self._lock:
                item = self._pending
                self._pending = None
                do_reset = self._reset_requested
                self._reset_requested = False
            if do_reset:
                self._body.reset()
                if self.segmentation is not None:
                    self.segmentation.reset()
                with self._lock:
                    self._prev_state = None
            if item is None:
                continue
            _, frame_bgr, t_s = item
            try:
                self._process_one(frame_bgr, t_s)
            except Exception as exc:  # noqa: BLE001 - never crash inference thread on one bad frame
                log.warning("Pose inference failed on frame: %s", exc)

    def _process_one(self, frame_bgr: np.ndarray, t_s: float) -> None:
        h, w = frame_bgr.shape[:2]
        # Downscale BEFORE BGR->RGB to cut memory bandwidth by ~25x at 1280x720.
        tw, th = compute_inference_size(w, h, self._inference_width)
        small_bgr = (
            cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
            if (tw != w or th != h)
            else frame_bgr
        )
        frame_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        pose = self._tracker.process(frame_rgb, int(t_s * 1000.0))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        state = self._body.update(pose, w, h, t_s)
        if self.segmentation is not None:
            # Same inference-resolution frame as the pose, so masks and landmarks stay aligned.
            self.segmentation.process(frame_rgb, pose, int(t_s * 1000.0), full_frame_bgr=frame_bgr)
        now = time.perf_counter()
        with self._lock:
            self._prev_state = self._state
            self._state = state
            self._infer_ms.append(dt_ms)
            self._pose_times.append(now)
