"""Keep measuring the wearer from the camera and refit the clothes when a size settles on a new value.

The first measurement (guide.GuidedSetup, 3 s) often cannot see every size: arms resting against the
body hide the chest edge, a turned head hides the neck. LiveBodyMeasure keeps reading the same sizes
(depth picture, or the person outline on a webcam) about ten times a second from frames where the
person faces the mirror, and keeps the median of the last few seconds. When a median differs from the
size the clothes were built for by more than CHANGE_M, refined() returns the corrected profile.

OutfitRefitter rebuilds the photo garments for that profile on a worker thread (56-93 ms per item on
the laptop, too long for the render loop); the main thread only uploads the result to the GPU.
Nothing here is saved: sizes live in memory for the current person only.
"""

from __future__ import annotations

import collections
import logging
import math
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from tryon.body import (
    ASSUMED_HALF_DEPTH_M,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    BodyProfile,
    BodyState,
    depth_joints,
    measure_visible_sample,
)
from tryon.depth_body import DEPTH_TO_WIDTH, LIMITS_M, OUTLINE_UNRELIABLE, measure_body, outline_depth_mm

log = logging.getLogger(__name__)

LIVE_KEYS = (
    "chest_half_width_m",
    "waist_half_width_m",
    "hip_half_width_m",
    "neck_width_m",
    "shoulder_rise_m",
    "upper_arm_radius_m",  # depth sensor only (OUTLINE_UNRELIABLE)
)
# Lengths between joints, readable with the depth sensor only, and the range an adult can have.
# Without them a person the 3 s measurement missed kept the average body's shoulders, torso and arms.
LENGTH_LIMITS_M = {
    "shoulder_width_m": (0.27, 0.50),
    "torso_length_m": (0.38, 0.68),
    "upper_arm_m": (0.20, 0.38),
    "forearm_m": (0.18, 0.34),
}
CHANGE_M = 0.015  # refit when a settled size differs this much from the one the clothes were built for
# An arm close to the body merges with it in the outline and makes a width read too wide, never too
# narrow, so widths take a low percentile instead of the median (live: chest median 30-37 cm).
WIDTH_PERCENTILE = 30.0
MIN_REFIT_INTERVAL_S = 5.0  # the clothes change size at most this often (a refit is visible)


class LiveBodyMeasure:
    def __init__(
        self,
        every_s: float = 0.1,
        window: int = 100,
        min_samples: int = 15,
        change_m: float = CHANGE_M,
        max_yaw_deg: float = 20.0,
        min_visibility: float = 0.6,
    ) -> None:
        self.every_s = every_s
        self.min_samples = min_samples
        self.change_m = change_m
        self.max_yaw_rad = math.radians(max_yaw_deg)
        self.min_visibility = min_visibility
        self._values = {k: collections.deque(maxlen=window) for k in (*LIVE_KEYS, *LENGTH_LIMITS_M)}
        self._last_t = -math.inf
        self._last_refit_t = -math.inf

    def reset(self) -> None:
        """A different person: forget everything measured so far."""
        for values in self._values.values():
            values.clear()
        self._last_t = -math.inf
        self._last_refit_t = -math.inf

    def samples(self, key: str) -> int:
        return len(self._values[key])

    def update(self, state: BodyState | None, depth_mm: np.ndarray | None, focal_px: float) -> None:
        """Read this frame's sizes if it is a good, new frame (at most every `every_s` seconds)."""
        if state is None or focal_px <= 0 or state.t - self._last_t < self.every_s - 1e-3:
            return
        turn = abs(math.atan2(math.sin(state.yaw), math.cos(state.yaw)))
        seen = min(float(state.visibility[LEFT_SHOULDER]), float(state.visibility[RIGHT_SHOULDER]))
        if (
            not state.facing_front
            or turn > self.max_yaw_rad
            or seen < self.min_visibility
            or state.tracking_confidence < 0.99
        ):
            return
        picture = depth_mm if depth_mm is not None else outline_depth_mm(state, focal_px)
        if picture is None:
            return
        self._last_t = state.t
        found = measure_body(picture, state.image_joints_px, state.visibility, state.frame_size_px, focal_px)
        for key in LIVE_KEYS:
            if depth_mm is None and key in OUTLINE_UNRELIABLE:
                continue
            if math.isfinite(found[key]):
                self._values[key].append(found[key])
        if depth_mm is not None:
            points, ok = depth_joints(
                state.image_joints_px,
                depth_mm,
                state.frame_size_px,
                focal_px,
                state.mask,
                behind_m=ASSUMED_HALF_DEPTH_M,
            )
            lengths = measure_visible_sample(points, np.where(ok, state.visibility, 0.0), self.min_visibility)
            for key, (low, high) in LENGTH_LIMITS_M.items():
                if ok[LEFT_SHOULDER] and ok[RIGHT_SHOULDER] and low <= lengths[key] <= high:
                    self._values[key].append(lengths[key])

    def _settled(self, key: str) -> float | None:
        values = self._values[key]
        if len(values) < self.min_samples:
            return None
        return float(np.percentile(values, WIDTH_PERCENTILE if "_half_width_" in key else 50.0))

    def complete(self, profile: BodyProfile) -> BodyProfile:
        """A new 3 s measurement: sizes it could not read are taken from what was seen live."""
        found = {k: v for k in LIVE_KEYS if getattr(profile, k) <= 0 and (v := self._settled(k)) is not None}
        if "chest_half_width_m" in found and profile.chest_half_depth_m <= 0:
            low, high = LIMITS_M["chest_half_depth_m"]
            found["chest_half_depth_m"] = float(
                np.clip(DEPTH_TO_WIDTH * found["chest_half_width_m"], low, high)
            )
        return replace(profile, **found) if found else profile

    def refined(self, profile: BodyProfile, side_depth_known: bool) -> tuple[BodyProfile, list[str]] | None:
        """The profile with every settled size that differs from it, or None if nothing changed.

        side_depth_known: the chest depth was read from a side view; otherwise it follows the chest width
        (DEPTH_TO_WIDTH), as in the first measurement."""
        if self._last_t - self._last_refit_t < MIN_REFIT_INTERVAL_S:
            return None
        changes: dict[str, float] = {}
        notes = []
        for key in (*LIVE_KEYS, *LENGTH_LIMITS_M):
            value = self._settled(key)
            if value is None:
                continue
            old = float(getattr(profile, key))
            if old > 0 and abs(value - old) <= self.change_m:
                continue
            changes[key] = value
            name = key.removesuffix("_m").replace("_half", "").replace("_", " ")
            size = 2 * value if "_half_" in key else value
            was = f"{100 * (2 * old if '_half_' in key else old):.0f} cm" if old > 0 else "rule of thumb"
            notes.append(f"{name} {100 * size:.0f} cm (was {was})")
        if not changes:
            return None
        self._last_refit_t = self._last_t
        if "chest_half_width_m" in changes and not side_depth_known:
            low, high = LIMITS_M["chest_half_depth_m"]
            changes["chest_half_depth_m"] = float(
                np.clip(DEPTH_TO_WIDTH * changes["chest_half_width_m"], low, high)
            )
        return replace(profile, **changes), notes


class OutfitLoader:
    """Latest-wins front of OutfitRefitter for the render loop: ask for an outfit, poll until it is ready.

    A request made while another one is still building replaces it, and the outdated result is dropped."""

    def __init__(self) -> None:
        self._worker = OutfitRefitter()
        self._wanted: tuple[tuple[tuple[Path, ...], bool], BodyProfile] | None = None
        self._building: tuple[tuple[tuple[Path, ...], bool], BodyProfile] | None = None
        self._shown: tuple[tuple[Path, ...], bool] | None = None

    @property
    def busy(self) -> bool:
        return self._wanted is not None or self._building is not None

    def request(self, dirs: list[Path], groomed: bool, profile: BodyProfile) -> None:
        self._wanted = ((tuple(dirs), groomed), profile)
        self._start()

    def _start(self) -> None:
        if self._building is None and self._wanted is not None:
            (dirs, groomed), profile = self._wanted
            if self._worker.start((dirs, groomed), list(dirs), profile, profile, groomed):
                self._building, self._wanted = self._wanted, None

    def poll(self) -> tuple[list, BodyProfile, bool] | None:
        """([(mesh, texture)], profile, same clothes as last time) once the newest request is built."""
        done = self._worker.poll()
        result = None
        if done is not None:
            key, layered, _, profile = done
            self._building = None
            if self._wanted is None:
                result = (layered, profile, key == self._shown)
                self._shown = key
        self._start()
        return result


class OutfitRefitter:
    """Rebuild photo garments for a new body on a worker thread; the GL upload stays on the main thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._done: tuple[Any, list, BodyProfile, BodyProfile] | None = None

    @property
    def busy(self) -> bool:
        """Rebuilding, or a finished rebuild has not been collected with poll() yet."""
        with self._lock:
            pending = self._done is not None
        return pending or (self._thread is not None and self._thread.is_alive())

    def start(
        self, key: Any, dirs: list[Path], base: BodyProfile, profile: BodyProfile, groomed: bool
    ) -> bool:
        """key: what the result belongs to (the outfit); base: the profile it replaces. False if busy."""
        if self.busy:
            return False
        self._thread = threading.Thread(
            target=self._run, args=(key, list(dirs), base, profile, groomed), name="refit", daemon=True
        )
        self._thread.start()
        return True

    def _run(
        self, key: Any, dirs: list[Path], base: BodyProfile, profile: BodyProfile, groomed: bool
    ) -> None:
        from tryon.garments.halo_loader import HaloGarmentError, layer_outfit, load_halo_garment

        loaded = []
        for d in dirs:
            try:
                loaded.append(load_halo_garment(d, profile, groomed=groomed))
            except HaloGarmentError as exc:  # one bad item must not stop the mirror
                log.warning("Skipping photo garment %s: %s", d, exc)
        layered = list(zip(layer_outfit([m for m, _ in loaded]), [t for _, t in loaded], strict=True))
        with self._lock:
            self._done = (key, layered, base, profile)

    def poll(self) -> tuple[Any, list, BodyProfile, BodyProfile] | None:
        """(key, [(mesh, texture)], base profile, new profile) once a rebuild has finished, else None."""
        with self._lock:
            done, self._done = self._done, None
        return done
