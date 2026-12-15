"""Snapshots of one live frame (key S), so a fit problem can be redrawn and measured later.

A snapshot holds the camera picture of a person. It is written only when the key is pressed, stays
under data/captures/ (ignored by git) and is never sent anywhere.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from tryon.body import BodyProfile, BodyState

CAPTURES_DIR = Path(__file__).resolve().parents[2] / "data" / "captures"
_ARRAYS = ("joints", "visibility", "image_joints_px", "hip_center", "shoulder_center", "neck", "spine")
_VALUES = (
    "t",
    "yaw",
    "facing_front",
    "root_screen_px",
    "depth_m",
    "tracking_confidence",
    "frame_size_px",
    "sensor_depth_m",
)


@dataclass
class Capture:
    frame_bgr: np.ndarray
    depth_mm: np.ndarray | None
    state: BodyState
    profile: BodyProfile
    garments: list[str]
    fov_horizontal_deg: float | None = None  # camera field of view; None in snapshots from before 2026-12-15


def save_capture(
    path: Path,
    frame_bgr: np.ndarray,
    depth_mm: np.ndarray | None,
    state: BodyState,
    profile: BodyProfile,
    garments: list[str],
    fov_horizontal_deg: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: getattr(state, name) for name in _ARRAYS}
    if state.mask is not None:
        arrays["mask"] = state.mask
    if depth_mm is not None:
        arrays["depth_mm"] = depth_mm
    meta = {
        "state": {name: getattr(state, name) for name in _VALUES},
        "profile": asdict(profile),
        "garments": garments,
        "fov_horizontal_deg": fov_horizontal_deg,
    }
    np.savez_compressed(path, frame_bgr=frame_bgr, meta=json.dumps(meta, default=float), **arrays)


def load_capture(path: Path) -> Capture:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        values = meta["state"]
        for name in ("root_screen_px", "frame_size_px"):
            values[name] = tuple(values[name])
        known = {f.name for f in fields(BodyProfile)}
        state = BodyState(
            **{name: data[name] for name in _ARRAYS},
            mask=data["mask"] if "mask" in data.files else None,
            **values,
        )
        return Capture(
            frame_bgr=data["frame_bgr"],
            depth_mm=data["depth_mm"] if "depth_mm" in data.files else None,
            state=state,
            profile=BodyProfile(**{k: v for k, v in meta["profile"].items() if k in known}),
            garments=list(meta["garments"]),
            fov_horizontal_deg=meta.get("fov_horizontal_deg"),
        )


def save_in_background(
    frame_bgr: np.ndarray,
    depth_mm: np.ndarray | None,
    state: BodyState,
    profile: BodyProfile,
    garments: list[str],
    directory: Path = CAPTURES_DIR,
    fov_horizontal_deg: float | None = None,
) -> tuple[Path, threading.Thread]:
    """Copy the data now, write the file on another thread (the mirror must not stall on the disk)."""
    path = (
        directory / f"capture_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() // 1_000_000 % 1000:03d}.npz"
    )
    args = (
        path,
        frame_bgr.copy(),
        None if depth_mm is None else depth_mm.copy(),
        replace(state, mask=None if state.mask is None else state.mask.copy()),
        profile,
        garments,
        fov_horizontal_deg,
    )
    thread = threading.Thread(target=save_capture, args=args, daemon=False)
    thread.start()
    return path, thread
