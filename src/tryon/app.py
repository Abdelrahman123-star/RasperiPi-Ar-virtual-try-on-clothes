"""Phase 1 live tracking debug application: `python -m tryon.app --profile laptop`.

Architecture:
- Capture thread (FrameSource): keeps latest mirrored BGR frame.
- Inference thread (InferenceWorker): runs PoseTracker -> BodyModel on the latest frame.
- Main thread: displays the latest frame + smoothed skeleton overlay + HUD + keyboard controls.
"""

from __future__ import annotations

import argparse
import collections
import logging
import math
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tryon.body import (
    SKELETON_EDGES,
    BodyCalibrator,
    BodyModel,
    BodyProfile,
    BodyShape,
    BodyState,
    blend_body_states,
    compute_focal_px,
    create_body_model,
    create_calibrator,
    predict_body_state,
)
from tryon.camera import FrameSource
from tryon.capture import save_in_background
from tryon.config import PROJECT_ROOT, load_config
from tryon.depth_body import SensorDistance, SideDepth, outline_depth_mm, side_half_depth_m, torso_depth_m
from tryon.fit_watch import LIVE_KEYS, LiveBodyMeasure, OutfitRefitter
from tryon.garments import (
    TextureSpec,
    default_body_profile,
    default_phase5_presets,
    discover_glb_garments,
    load_or_build_texture,
    load_or_generate_garment,
    load_or_generate_glb_garment,
    resolve_garment_mapping,
    texture_spec_from_item,
)
from tryon.garments.halo_loader import HaloGarmentError, layer_outfit, load_halo_garment
from tryon.garments.halo_outfits import HaloOutfit, HaloWardrobe, scan_halo_wardrobe
from tryon.garments.input_watcher import WardrobeInputWatcher
from tryon.gestures import Countdown, HandButtons
from tryon.guide import Advice, AutoMeasure, DressGate, GuideBanner, PositionGuide
from tryon.pose import PoseTracker, compute_inference_size, create_pose_tracker
from tryon.reconstruct.pipeline import WARDROBE_DIR, WARDROBE_INPUTS_DIR
from tryon.reconstruct.report import notice_line
from tryon.render import ModernGLRenderer, create_renderer
from tryon.render.occlusion import arm_front_mask
from tryon.segmentation import SegmentationPipeline, create_segmentation_pipeline
from tryon.wardrobe import (
    WardrobeItem,
    WardrobeSyncWorker,
    create_supabase_repository_from_env,
)

log = logging.getLogger(__name__)

# Demo top types ([T] switches) and Phase 5 textured style presets ([G] cycles).
_TOP_TYPES: tuple[str, ...] = ("tshirt", "longsleeve")
_TEXTURE_PRESETS = default_phase5_presets()


# --outfits without a file name: data/wardrobe/outfits.json if present, else one outfit per item
WARDROBE_OUTFITS_DEFAULT = Path("data/wardrobe/outfits.json")


def _parse_source(value: str | int) -> int | str:
    if isinstance(value, int):
        return value
    return int(value) if value.isdigit() else value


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


def draw_skeleton(frame: np.ndarray, state: BodyState, min_vis: float = 0.35) -> None:
    """Draw the smoothed 2D skeleton and derived hip/shoulder markers onto `frame` in place."""
    pts = state.image_joints_px
    vis = state.visibility
    alpha = state.tracking_confidence
    bone_color = (0, int(220 * alpha), int(255 * (1.0 - alpha)))
    joint_color = (50, int(255 * alpha), 50)

    for a, b in SKELETON_EDGES:
        if vis[a] >= min_vis and vis[b] >= min_vis:
            p1 = (int(pts[a, 0]), int(pts[a, 1]))
            p2 = (int(pts[b, 0]), int(pts[b, 1]))
            cv2.line(frame, p1, p2, bone_color, 2, cv2.LINE_AA)

    for idx in range(pts.shape[0]):
        if vis[idx] >= min_vis:
            cv2.circle(frame, (int(pts[idx, 0]), int(pts[idx, 1])), 4, joint_color, -1, cv2.LINE_AA)

    rx, ry = int(state.root_screen_px[0]), int(state.root_screen_px[1])
    cv2.drawMarker(frame, (rx, ry), (255, 200, 0), cv2.MARKER_CROSS, 14, 2)


def draw_hud(
    frame: np.ndarray,
    render_fps: float,
    pose_fps: float,
    p50_ms: float,
    p95_ms: float,
    state: BodyState | None,
    calibrator: BodyCalibrator,
    now_s: float,
) -> None:
    """Draw compact performance and tracking telemetry in the top-left corner."""
    lines = [
        f"Render: {render_fps:5.1f} FPS | Pose: {pose_fps:5.1f} FPS (p50 {p50_ms:.1f} / p95 {p95_ms:.1f} ms)",
    ]
    if state is not None:
        facing = "FRONT" if state.facing_front else "BACK"
        lines.append(
            f"Yaw: {math.degrees(state.yaw):+6.1f} deg | Facing: {facing} | "
            f"Depth: {state.depth_m:.2f} m | Conf: {state.tracking_confidence:.2f}"
        )
    else:
        lines.append("Pose: not detected")

    if calibrator.active:
        pct = int(calibrator.progress(now_s) * 100)
        lines.append(f"Calibrating: {pct:3d}% - {calibrator.status_message}")
    else:
        lines.append(f"{calibrator.status_message} | [C]alibrate [R]eset [Q]uit")

    cv2.rectangle(frame, (8, 8), (670, 18 + 24 * len(lines)), (20, 20, 20), -1)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (16, 30 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)


def _resolve_profile_path(cfg: dict[str, Any]) -> Path:
    raw = Path(cfg["calibration"]["profile_path"])
    return raw if raw.is_absolute() else PROJECT_ROOT / raw


def _compute_fps(timestamps: collections.deque[float]) -> float:
    if len(timestamps) < 2 or timestamps[-1] <= timestamps[0]:
        return 0.0
    return (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])


def _handle_calibration(
    calibrator: BodyCalibrator,
    state: BodyState | None,
    profile_path: Path,
    worker: InferenceWorker,
    persist: bool = True,
    depth_mm: np.ndarray | None = None,
    focal_px: float = 0.0,
) -> BodyProfile | None:
    if state is None or not calibrator.active:
        return None
    new_profile = calibrator.update(state, depth_mm, focal_px)
    if new_profile is not None:
        worker.set_profile(new_profile)
        if persist:
            new_profile.save(profile_path)
            log.info("Saved calibrated body profile to %s: %s", profile_path, new_profile)
        else:
            log.info("Auto-calibrated body (kept in memory only): %s", new_profile)
        log.info("Calibration: %s", calibrator.status_message)
        log.info(
            "Measured with %s: shoulders %.0f cm, hips %.0f cm, torso %.0f cm, upper arm %.0f cm, "
            "forearm %.0f cm",
            "depth"
            if calibrator.used_depth
            else "the person outline"
            if calibrator.used_outline
            else "the colour picture only",
            *(
                100 * v
                for v in (
                    new_profile.shoulder_width_m,
                    new_profile.hip_width_m,
                    new_profile.torso_length_m,
                    new_profile.upper_arm_m,
                    new_profile.forearm_m,
                )
            ),
        )
        p = new_profile
        sizes = {
            "chest": 2 * p.chest_half_width_m,
            "waist": 2 * p.waist_half_width_m,
            "hips": 2 * p.hip_half_width_m,
            "chest depth": 2 * p.chest_half_depth_m,
            "neck": p.neck_width_m,
            "shoulder top above joint": p.shoulder_rise_m,
        }
        log.info(
            "Body widths used for the clothes: %s",
            ", ".join(
                f"{k} {100 * v:.0f} cm" if v > 0 else f"{k} not measured (rule of thumb)"
                for k, v in sizes.items()
            ),
        )
    return new_profile


def _display_frame(
    frame_bgr: np.ndarray,
    state: BodyState | None,
    render_times: collections.deque[float],
    pose_stats: tuple[float, float, float],
    calibrator: BodyCalibrator,
    now_s: float,
    loop_start: float,
) -> float:
    canvas = frame_bgr.copy()
    if state is not None:
        draw_skeleton(canvas, state)
    render_times.append(loop_start)
    r_fps = _compute_fps(render_times)
    pose_fps, p50_ms, p95_ms = pose_stats
    draw_hud(canvas, r_fps, pose_fps, p50_ms, p95_ms, state, calibrator, now_s)
    cv2.imshow("AR Mirror - Phase 1 Debug", canvas)
    return r_fps


def _setup_pipeline(
    cfg: dict[str, Any], source_override: str | None
) -> tuple[FrameSource, PoseTracker, InferenceWorker, BodyCalibrator, Path]:
    cam = cfg["camera"]
    source = _parse_source(source_override if source_override is not None else cam["source"])
    profile_path = _resolve_profile_path(cfg)
    profile = BodyProfile.load(profile_path)
    frame_source = FrameSource(
        source=source,
        width=int(cam["width"]),
        height=int(cam["height"]),
        fps=int(cam["fps"]),
        mirror=bool(cam["mirror"]),
        depth=bool(cam.get("depth", False)),
    )
    tracker = create_pose_tracker(cfg)
    worker = InferenceWorker(
        tracker,
        create_body_model(cfg, profile=profile),
        inference_width=int(cfg["pose"]["inference_width"]),
        max_prediction_s=float(cfg["smoothing"].get("max_prediction_s", 0.045)),
        segmentation=create_segmentation_pipeline(cfg),
    )
    calibrator = create_calibrator(cfg)
    if profile is not None:
        calibrator.status_message = f"Loaded profile (shoulder {profile.shoulder_width_m:.2f} m)"
    return frame_source, tracker, worker, calibrator, profile_path


def _resolve_wardrobe_cache_dir(cfg: dict[str, Any]) -> Path:
    raw = Path(cfg.get("wardrobe", {}).get("cache_dir", "data/cache"))
    return raw if raw.is_absolute() else PROJECT_ROOT / raw


def _partition_wardrobe(
    items: list[WardrobeItem],
) -> tuple[list[WardrobeItem], list[WardrobeItem], list[WardrobeItem]]:
    tops: list[WardrobeItem] = []
    bottoms: list[WardrobeItem] = []
    outers: list[WardrobeItem] = []
    for item in items:
        slot = resolve_garment_mapping(item.category, item.subtype).slot
        if slot == "bottom":
            bottoms.append(item)
        elif slot == "outer":
            outers.append(item)
        else:
            tops.append(item)
    return tops, bottoms, outers


def _load_outfit(
    renderer: ModernGLRenderer,
    profile: BodyProfile,
    preset_idx: int,
    top_idx: int = 0,
    wardrobe_items: list[WardrobeItem] | None = None,
    bottom_idx: int = 0,
    outer_idx: int = 0,
    use_wardrobe: bool = True,
    halo_garment: list[Path] | None = None,
    halo_groomed: bool = True,
    halo_only: bool = False,
) -> str:
    """halo_only: draw only the photo garments (the user's outfit), no demo/wardrobe fallbacks."""
    tops, bottoms, outers = _partition_wardrobe(wardrobe_items or [])
    preset_label, top_preset_tex, bot_preset_tex = _TEXTURE_PRESETS[preset_idx % len(_TEXTURE_PRESETS)]
    layers: list[tuple[Any, tuple[float, float, float], Any]] = []
    parts_label: list[str] = []

    # Photo-reconstructed HALO garments (--halo-garment, repeatable) replace the slot of their
    # category: bottoms (jeans, layer 0) the bottom, tops (layer 1) the top. They are loaded by their
    # own loader (generated weights + photo atlas, refit to this body, no auto-skin).
    halo_top: tuple[Any, Any] | None = None
    halo_bottom: tuple[Any, Any] | None = None
    halo_loaded = []
    for h_dir in halo_garment or []:
        try:
            halo_loaded.append(load_halo_garment(h_dir, profile, groomed=halo_groomed))
        except HaloGarmentError as exc:  # one bad item must not stop the mirror
            log.warning("Skipping photo garment %s: %s", h_dir, exc)
    layered = list(zip(layer_outfit([m for m, _ in halo_loaded]), [t for _, t in halo_loaded], strict=True))
    for h_mesh, h_tex in layered:
        if h_mesh.layer == 0:
            halo_bottom = (h_mesh, h_tex)
        else:
            halo_top = (h_mesh, h_tex)

    if halo_only:  # every item of the outfit (bottom, top, jacket), drawn in layer order
        renderer.set_garments([(m, t.dominant_color, t) for m, t in layered], profile)
        return " / ".join(m.name for m, _ in sorted(layered, key=lambda h: h[0].layer)) or "no garments yet"

    # Layer 0: Bottom (HALO bottom, wardrobe bottom or built-in pants/shorts fallback).
    if halo_bottom is not None:
        h_mesh, h_tex = halo_bottom
        layers.append((h_mesh, h_tex.dominant_color, h_tex))
        parts_label.append(f"{h_mesh.name}(halo)")
    elif use_wardrobe and bottoms:
        b_item = bottoms[bottom_idx % len(bottoms)]
        b_type = resolve_garment_mapping(b_item.category, b_item.subtype).garment_type
        _, b_mesh = load_or_generate_garment(b_type, profile)
        b_tex = load_or_build_texture(texture_spec_from_item(b_item))
        layers.append((b_mesh, b_tex.dominant_color, b_tex))
        parts_label.append(b_item.name)
    else:
        b_type = "shorts" if (bottom_idx % 2 == 1) else "pants"
        _, b_mesh = load_or_generate_garment(b_type, profile)
        b_tex = load_or_build_texture(bot_preset_tex)
        layers.append((b_mesh, b_tex.dominant_color, b_tex))

    # Layer 1: Top.
    if halo_top is not None:
        h_mesh, h_tex = halo_top
        layers.append((h_mesh, h_tex.dominant_color, h_tex))
        parts_label.append(f"{h_mesh.name}(halo)")
    elif use_wardrobe and tops:
        t_item = tops[top_idx % len(tops)]
        t_type = resolve_garment_mapping(t_item.category, t_item.subtype).garment_type
        _, t_mesh = load_or_generate_garment(t_type, profile)
        t_tex = load_or_build_texture(texture_spec_from_item(t_item))
        layers.append((t_mesh, t_tex.dominant_color, t_tex))
        parts_label.append(t_item.name)
    else:
        glb_files = discover_glb_garments()
        loaded_glb = False
        if glb_files:
            glb_path = glb_files[top_idx % len(glb_files)]
            try:
                _, t_mesh, embedded_tex = load_or_generate_glb_garment(glb_path, profile)
                if embedded_tex is not None:
                    layers.append((t_mesh, embedded_tex.dominant_color, embedded_tex))
                    parts_label.append(f"{glb_path.stem}(glb)")
                else:
                    t_tex = load_or_build_texture(top_preset_tex)
                    layers.append((t_mesh, t_tex.dominant_color, t_tex))
                    parts_label.append(f"{glb_path.stem}:{preset_label}")
                loaded_glb = True
            except Exception as exc:
                log.warning("Skipping incompatible .glb %s: %s", glb_path.name, exc)
        if not loaded_glb:
            t_type = _TOP_TYPES[top_idx % len(_TOP_TYPES)]
            _, t_mesh = load_or_generate_garment(t_type, profile)
            t_tex = load_or_build_texture(top_preset_tex)
            layers.append((t_mesh, t_tex.dominant_color, t_tex))
            parts_label.append(f"{t_type}:{preset_label}")

    # Layer 3: Optional Outer layer (0 = none; 1..N = wardrobe outers or demo charcoal jacket).
    if outer_idx > 0:
        if use_wardrobe and outers:
            o_item = outers[(outer_idx - 1) % len(outers)]
            _, o_mesh = load_or_generate_garment("jacket", profile)
            o_tex = load_or_build_texture(texture_spec_from_item(o_item))
            layers.append((o_mesh, o_tex.dominant_color, o_tex))
            parts_label.append(f"+{o_item.name}")
        else:
            _, o_mesh = load_or_generate_garment("jacket", profile)
            o_tex = load_or_build_texture(
                TextureSpec(name="demo_jacket", pattern="solid", primary_color=(0.15, 0.17, 0.20))
            )
            layers.append((o_mesh, o_tex.dominant_color, o_tex))
            parts_label.append("+Jacket")

    renderer.set_garments(layers, profile)
    return " / ".join(parts_label)


def _pick_halo_outfit(outfits: list[HaloOutfit], idx: int) -> tuple[list[Path], str]:
    """Item folders + name of outfit idx (empty while nothing is built yet)."""
    if not outfits:
        return [], "no garments yet"
    o = outfits[idx % len(outfits)]
    return list(o.items), o.name


def _format_gl_title(
    r_fps: float,
    pose_fps: float,
    state: BodyState | None,
    renderer: ModernGLRenderer,
    calibrator: BodyCalibrator,
    now_s: float,
    outfit_label: str,
    wardrobe_status: str = "offline",
) -> str:
    mode = renderer.view_mode.capitalize()
    occ = "ON" if renderer.occluders_enabled else "OFF"
    msk = "ON" if renderer.mask_clipping else "OFF"
    if state is not None:
        face = "F" if state.facing_front else "B"
        pose_txt = f"Yaw {math.degrees(state.yaw):+5.1f}d({face}) Z {state.depth_m:.2f}m"
    else:
        pose_txt = "No pose"
    cal_txt = (
        f"Cal {int(calibrator.progress(now_s) * 100)}%"
        if calibrator.active
        else "[1]Top [2]Bot [3]Out [T]ype [G]style [C]al [Q]uit"
    )
    return (
        f"AR Mirror | R:{r_fps:4.1f} P:{pose_fps:4.1f} | {pose_txt} | "
        f"{mode}({outfit_label}) [{wardrobe_status}] Occ:{occ} Mask:{msk} | {cal_txt}"
    )


class _ScreenNotice:
    """Text drawn on a copy of the camera frame (the frame is already mirrored, so it reads right).

    Costs nothing while there is no message; the copy reuses one buffer."""

    def __init__(self, duration_s: float = 12.0) -> None:
        self.duration_s = duration_s
        self._text = ""
        self._until = 0.0
        self._canvas: np.ndarray | None = None

    def show(self, text: str, now_s: float) -> None:
        self._text, self._until = text, now_s + self.duration_s

    def apply(self, frame: np.ndarray, now_s: float, busy_text: str = "") -> np.ndarray:
        text = busy_text or (self._text if now_s < self._until else "")
        if not text:
            return frame
        if self._canvas is None or self._canvas.shape != frame.shape:
            self._canvas = np.empty_like(frame)
        np.copyto(self._canvas, frame)
        h, w = frame.shape[:2]
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
        scale = min(w / 1100.0, 0.94 * w / max(tw, 1))
        org = (int(0.03 * w), int(0.07 * h))
        for color, thickness in (((0, 0, 0, 255), 3), ((255, 255, 255, 255), 1)):
            cv2.putText(
                self._canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
            )
        return self._canvas


def _button_choices(halo_mode: bool, wardrobe: HaloWardrobe | None) -> list[tuple[str, str, int]]:
    """Hand buttons to offer: a button that could not change anything is left out."""
    photo = ("photo", "Photo", 1)
    if not halo_mode:
        return [("next_top_item", "Top", -1), ("next_bottom_item", "Bottom", 1), photo]
    choices = [("next_outfit", "Next", -1)]
    if wardrobe is not None and wardrobe.file_outfits is None and len(wardrobe.bottoms) > 1:
        choices.append(("next_bottom_item", "Bottom", 1))
    return [*choices, photo]


def _run_gl_loop(
    cfg: dict[str, Any],
    frame_source: FrameSource,
    worker: InferenceWorker,
    calibrator: BodyCalibrator,
    profile_path: Path,
    duration_s: float,
    enable_remote_sync: bool = True,
    halo_garment: list[Path] | None = None,
    halo_wardrobe: HaloWardrobe | None = None,
    halo_rescan: Callable[[], HaloWardrobe] | None = None,
    input_watcher: WardrobeInputWatcher | None = None,
) -> collections.deque[float]:
    renderer = create_renderer(cfg)
    # Photo outfits (default mode): G / 1 = next outfit, 2 = next bottom under the tops. Outfits are
    # loaded on the key press only, never per frame; new items from the background builder join.
    halo_mode = halo_wardrobe is not None
    halo_outfit_idx = 0
    halo_bottom_idx = 0
    halo_outfits: list[HaloOutfit] = halo_wardrobe.outfits() if halo_wardrobe is not None else []
    if halo_mode:
        halo_garment, first_name = _pick_halo_outfit(halo_outfits, 0)
        log.info("Outfit 1/%d: %s", max(len(halo_outfits), 1), first_name)
    frames_total = 0
    frames_no_body = 0  # tracking lost: garment not shown
    frames_fading = 0  # tracking lost: garment held / fading
    halo_groomed = True  # B key: groomed photo garments vs raw photo texture
    # Each new person is measured once they stand well (see guide.py). Kept in memory only.
    measure = AutoMeasure()
    fov = float(cfg["camera"]["fov_horizontal_deg"])
    loaded_profile = BodyProfile.load(profile_path)
    active_profile = loaded_profile or default_body_profile()
    if loaded_profile is None:
        log.warning(
            "No body calibration yet: garments use a default body. Stand so your upper body is visible "
            "and press C to calibrate (garments are then refitted to you)."
        )
    wardrobe_cache_dir = _resolve_wardrobe_cache_dir(cfg)
    remote_repo = create_supabase_repository_from_env() if enable_remote_sync else None
    sync_worker = WardrobeSyncWorker(
        cache_dir=wardrobe_cache_dir,
        remote=remote_repo,
        sync_interval_s=float(cfg.get("wardrobe", {}).get("sync_interval_s", 300.0)),
    )
    sync_worker.start()

    preset_idx = 0
    top_idx = 0
    bottom_idx = 0
    outer_idx = 0
    use_wardrobe = False
    w_items, last_w_ver, w_status = sync_worker.snapshot()
    outfit_label = _load_outfit(
        renderer,
        active_profile,
        preset_idx,
        top_idx,
        w_items,
        bottom_idx,
        outer_idx,
        use_wardrobe,
        halo_garment,
        halo_groomed=halo_groomed,
        halo_only=halo_mode,
    )
    render_times: collections.deque[float] = collections.deque(maxlen=60)
    last_item: tuple[int, np.ndarray] | None = None
    ui_blank: np.ndarray | None = None  # transparent layer for text and buttons, drawn over the clothes
    displayed_state: BodyState | None = None
    t0 = time.perf_counter()
    prev_loop_t = t0
    last_title_t = t0
    target_period = 1.0 / max(int(cfg["render"]["target_fps"]), 1)
    smooth_tau = float(cfg["smoothing"].get("render_smooth_tau_s", 0.022))
    # Short text on the mirror about the photo builds (the terminal is not visible on a TV).
    notice = _ScreenNotice()
    # Large "step back" / "hold still" text for the person; there is no keyboard at a mirror.
    guide = PositionGuide(frame_source.mirror)
    show_guide = bool(cfg.get("guide", {}).get("enabled", True))
    banner = GuideBanner()
    sensor_distance = SensorDistance()
    side_depth = SideDepth()  # chest depth, read the first time the person turns sideways
    # After the first measurement the body keeps being measured from the camera; settled new sizes
    # refit the photo clothes on a worker thread (fit_watch.py).
    live_measure = LiveBodyMeasure()
    refitter = OutfitRefitter()
    dress_gate = DressGate(bool(cfg.get("guide", {}).get("dress_only_with_hips", False)))
    shown: BodyState | None = None  # the state the clothes were last drawn with
    hand_buttons = HandButtons() if cfg.get("guide", {}).get("hand_buttons", True) else None
    countdown = Countdown()  # started by the "Photo" hand button
    if input_watcher is not None:
        notice.show(notice_line(WARDROBE_DIR), now_s=0.0)
    try:
        while not renderer.should_close():
            loop_start = time.perf_counter()
            dt_loop = max(loop_start - prev_loop_t, 1e-4)
            prev_loop_t = loop_start
            now_s = loop_start - t0
            if duration_s > 0.0 and now_s >= duration_s:
                break
            pressed = None
            item = frame_source.read()
            if item is not None:
                last_item = item
                worker.submit(item[0], item[1], now_s)
            raw_state, pose_fps, p50_ms, p95_ms = worker.latest(now_s)
            glide_alpha = 1.0 - math.exp(-dt_loop / smooth_tau) if smooth_tau > 1e-4 else 1.0
            state = blend_body_states(displayed_state, raw_state, glide_alpha)
            displayed_state = state
            depth_mm = frame_source.latest_depth()
            focal_px = 0.0
            if last_item is not None:
                size = (last_item[1].shape[1], last_item[1].shape[0])
                focal_px = compute_focal_px(size[0], fov)
                guide.update(raw_state, now_s, size, depth_mm)
            measure.update(guide, calibrator, raw_state is not None and raw_state.facing_front, now_s)
            new_prof = _handle_calibration(
                calibrator,
                raw_state,
                profile_path,
                worker,
                persist=not measure.running,
                depth_mm=depth_mm,
                focal_px=focal_px,
            )
            if measure.running and not calibrator.active:
                measure.finished(new_prof, now_s)
                if new_prof is None:
                    log.info("Auto-calibration: %s", calibrator.status_message)
            if new_prof is not None:
                side_depth.reset()
                # same person: what the 3 s measurement could not read comes from the live readings
                completed = live_measure.complete(new_prof)
                if completed != new_prof:
                    filled = [k for k in LIVE_KEYS if getattr(completed, k) != getattr(new_prof, k)]
                    log.info("Taken from the live readings (not seen in the 3 s): %s", ", ".join(filled))
                new_prof = completed
            elif (
                raw_state is not None
                and not side_depth.done
                and active_profile.chest_half_width_m > 0
                # webcam: the person outline stands in for the depth picture
                and (side_view := depth_mm if depth_mm is not None else outline_depth_mm(raw_state, focal_px))
                is not None
            ):
                half = side_depth.update(
                    side_half_depth_m(
                        side_view,
                        raw_state.image_joints_px,
                        raw_state.visibility,
                        size,
                        focal_px,
                        yaw_rad=raw_state.yaw,
                        chest_half_width_m=active_profile.chest_half_width_m,
                    )
                )
                if half is not None:
                    log.info("Chest depth seen from the side: %.0f cm", 200 * half)
                    new_prof = replace(active_profile, chest_half_depth_m=half)
            refit = refitter.poll()
            # only if nothing else changed the outfit or the body while it was being rebuilt
            if (
                refit is not None
                and refit[0] == (tuple(halo_garment or []), halo_groomed)
                and refit[2] is active_profile
                and new_prof is None
            ):
                upload_t = time.perf_counter()
                renderer.set_garments(
                    [(m, t.dominant_color, t) for m, t in refit[1]], refit[3], keep_textures=True
                )
                active_profile = refit[3]
                log.info("Clothes refitted (GPU upload %.0f ms)", 1000 * (time.perf_counter() - upload_t))
            if guide.advice is Advice.NOBODY and not guide.ready:
                live_measure.reset()  # they left: the next person starts from their own measurement
            elif halo_mode and new_prof is None and not calibrator.active and halo_garment:
                live_measure.update(raw_state, depth_mm, focal_px)
                found = None if refitter.busy else live_measure.refined(active_profile, side_depth.done)
                if found is not None:
                    key = (tuple(halo_garment), halo_groomed)
                    refitter.start(key, halo_garment, active_profile, found[0], halo_groomed)
                    log.info("Refitting the clothes to sizes measured live: %s", ", ".join(found[1]))
            if new_prof is not None:
                active_profile = new_prof
                outfit_label = _load_outfit(
                    renderer,
                    active_profile,
                    preset_idx,
                    top_idx,
                    w_items,
                    bottom_idx,
                    outer_idx,
                    use_wardrobe,
                    halo_garment,
                    halo_groomed=halo_groomed,
                    halo_only=halo_mode,
                )
            if input_watcher is not None and halo_rescan is not None and input_watcher.poll_finished():
                try:
                    new_wardrobe = halo_rescan()
                except ValueError as exc:
                    log.warning("Wardrobe not reloaded: %s", exc)
                else:
                    notice.show(notice_line(WARDROBE_DIR), now_s)
                    old_names = halo_wardrobe.item_names if halo_wardrobe is not None else set()
                    halo_mode = halo_mode or bool(new_wardrobe.outfits())
                    for name in sorted(new_wardrobe.item_names - old_names):
                        log.info("New garment ready: %s (press G to switch)", name)
                    cur_name = (
                        halo_outfits[halo_outfit_idx % len(halo_outfits)].name if halo_outfits else None
                    )
                    halo_wardrobe = new_wardrobe
                    halo_outfits = new_wardrobe.outfits(halo_bottom_idx)
                    names = [o.name for o in halo_outfits]
                    halo_outfit_idx = names.index(cur_name) if cur_name in names else 0
                    halo_garment, _ = _pick_halo_outfit(halo_outfits, halo_outfit_idx)
                    outfit_label = _load_outfit(
                        renderer,
                        active_profile,
                        preset_idx,
                        top_idx,
                        w_items,
                        bottom_idx,
                        outer_idx,
                        use_wardrobe,
                        halo_garment,
                        halo_groomed=halo_groomed,
                        halo_only=halo_mode,
                    )
            cur_items, cur_ver, w_status = sync_worker.snapshot()
            if cur_ver != last_w_ver:
                w_items, last_w_ver = cur_items, cur_ver
                outfit_label = _load_outfit(
                    renderer,
                    active_profile,
                    preset_idx,
                    top_idx,
                    w_items,
                    bottom_idx,
                    outer_idx,
                    use_wardrobe,
                    halo_garment,
                    halo_groomed=halo_groomed,
                    halo_only=halo_mode,
                )
            if last_item is not None:
                frames_total += 1
                if state is None:
                    frames_no_body += 1
                elif state.tracking_confidence < 0.999:
                    frames_fading += 1
                building = input_watcher is not None and input_watcher.building
                if ui_blank is None or ui_blank.shape[:2] != last_item[1].shape[:2]:
                    ui_blank = np.zeros((*last_item[1].shape[:2], 4), np.uint8)
                screen = notice.apply(ui_blank, now_s, "Preparing new clothes..." if building else "")
                if hand_buttons is not None:
                    # only for someone who is standing well and has been measured
                    # hidden while counting down, so that posing cannot press anything
                    if guide.ready and not calibrator.active and not countdown.running:
                        hand_buttons.set_choices(_button_choices(halo_mode, halo_wardrobe))
                        pressed = hand_buttons.update(raw_state, now_s, size)
                        screen = hand_buttons.draw(screen)
                    else:
                        hand_buttons.reset()
                if countdown.running:
                    screen = banner.apply(screen, countdown.text(now_s), "Take your pose")
                elif show_guide:
                    text = measure.text(calibrator, now_s) or guide.text(now_s)
                    screen = banner.apply(screen, *text)
                if depth_mm is not None and state is not None and item is not None:
                    renderer.set_front_mask(
                        arm_front_mask(
                            depth_mm,
                            state.image_joints_px,
                            state.visibility,
                            (last_item[1].shape[1], last_item[1].shape[0]),
                            focal_px,
                            renderer.sleeve_end,
                            active_profile.chest_half_depth_m,
                            state.joints,
                        )
                    )
                elif depth_mm is None:
                    renderer.set_front_mask(None)
                shown = state
                if state is None:
                    sensor_distance.reset()
                elif depth_mm is not None and active_profile.chest_half_width_m > 0:
                    # this person was measured with the sensor: place the clothes at the real distance,
                    # and do not rescale them a second time from the outline
                    front = torso_depth_m(
                        depth_mm, state.image_joints_px, state.visibility, last_item[1].shape[1]
                    )
                    distance = sensor_distance.update(front, active_profile.chest_half_depth_m, now_s)
                    shown = replace(state, sensor_depth_m=distance, shape=BodyShape())
                visible = dress_gate.update(guide.advice, dt_loop)
                drawn = shown
                if drawn is not None and visible < 1.0:
                    drawn = replace(drawn, tracking_confidence=drawn.tracking_confidence * visible)
                renderer.set_overlay(None if screen is ui_blank else screen, new_frame=item is not None)
                renderer.render_frame(last_item[0], last_item[1], drawn)
                render_times.append(loop_start)
                if loop_start - last_title_t >= 0.5:
                    r_fps = _compute_fps(render_times)
                    renderer.set_title(
                        _format_gl_title(
                            r_fps,
                            pose_fps,
                            state,
                            renderer,
                            calibrator,
                            now_s,
                            outfit_label,
                            w_status,
                        )
                    )
                    log.debug("perf render=%.1f pose=%.1f p50=%.1f p95=%.1f", r_fps, pose_fps, p50_ms, p95_ms)
                    last_title_t = loop_start
            renderer.poll_events()
            if countdown.finished(now_s):
                pressed = "snapshot"
            for action in renderer.pop_actions() + ([pressed] if pressed else []):
                if action == "photo":
                    countdown.start(now_s)
                elif action == "snapshot":
                    if shown is not None and last_item is not None:
                        names = [p.name for p in halo_garment or []]
                        path, _ = save_in_background(
                            last_item[1], depth_mm, shown, active_profile, names, fov_horizontal_deg=fov
                        )
                        log.info("Snapshot saved to %s (stays on this PC)", path)
                        notice.show("Snapshot saved", now_s=now_s)
                    else:
                        notice.show("Nobody to photograph", now_s=now_s)
                elif action == "calibrate":
                    calibrator.start(now_s)
                    measure.running = False  # manual C: saved to disk as before
                elif action == "reset":
                    worker.request_reset()
                    displayed_state = None
                elif action == "toggle_groom" and halo_garment:
                    # before/after demo: groomed photo garment vs the raw photo texture
                    halo_groomed = not halo_groomed
                    log.info("Photo garments: %s", "groomed" if halo_groomed else "raw photo")
                    outfit_label = _load_outfit(
                        renderer,
                        active_profile,
                        preset_idx,
                        top_idx,
                        w_items,
                        bottom_idx,
                        outer_idx,
                        use_wardrobe,
                        halo_garment,
                        halo_groomed=halo_groomed,
                        halo_only=halo_mode,
                    )
                elif halo_mode and action in ("next_outfit", "next_top_item", "next_bottom_item"):
                    if action == "next_bottom_item":
                        if halo_wardrobe is None or halo_wardrobe.file_outfits is not None:
                            log.info("Key 2: bottoms are fixed by outfits.json")
                            continue
                        if len(halo_wardrobe.bottoms) < 2:
                            log.info("Key 2: no other bottom to switch to")
                            continue
                        halo_bottom_idx += 1
                        halo_outfits = halo_wardrobe.outfits(halo_bottom_idx)
                    elif halo_outfits:
                        halo_outfit_idx = (halo_outfit_idx + 1) % len(halo_outfits)
                    halo_garment, outfit_name = _pick_halo_outfit(halo_outfits, halo_outfit_idx)
                    log.info("Outfit %d/%d: %s", halo_outfit_idx + 1, max(len(halo_outfits), 1), outfit_name)
                    outfit_label = _load_outfit(
                        renderer,
                        active_profile,
                        preset_idx,
                        top_idx,
                        w_items,
                        bottom_idx,
                        outer_idx,
                        use_wardrobe,
                        halo_garment,
                        halo_groomed=halo_groomed,
                        halo_only=halo_mode,
                    )
                elif action == "next_outfit":
                    use_wardrobe = False
                    preset_idx = (preset_idx + 1) % len(_TEXTURE_PRESETS)
                    outfit_label = _load_outfit(
                        renderer,
                        active_profile,
                        preset_idx,
                        top_idx,
                        w_items,
                        bottom_idx,
                        outer_idx,
                        use_wardrobe,
                        halo_garment,
                        halo_groomed=halo_groomed,
                        halo_only=halo_mode,
                    )
                elif action == "next_top":
                    use_wardrobe = False
                    n_tops = max(len(discover_glb_garments()), len(_TOP_TYPES))
                    top_idx = (top_idx + 1) % n_tops
                    outfit_label = _load_outfit(
                        renderer,
                        active_profile,
                        preset_idx,
                        top_idx,
                        w_items,
                        bottom_idx,
                        outer_idx,
                        use_wardrobe,
                        halo_garment,
                        halo_groomed=halo_groomed,
                        halo_only=halo_mode,
                    )
                elif action == "next_top_item":
                    use_wardrobe = True
                    top_idx += 1
                    outfit_label = _load_outfit(
                        renderer,
                        active_profile,
                        preset_idx,
                        top_idx,
                        w_items,
                        bottom_idx,
                        outer_idx,
                        use_wardrobe,
                        halo_garment,
                        halo_groomed=halo_groomed,
                        halo_only=halo_mode,
                    )
                elif action == "next_bottom_item":
                    use_wardrobe = True
                    bottom_idx += 1
                    outfit_label = _load_outfit(
                        renderer,
                        active_profile,
                        preset_idx,
                        top_idx,
                        w_items,
                        bottom_idx,
                        outer_idx,
                        use_wardrobe,
                        halo_garment,
                        halo_groomed=halo_groomed,
                        halo_only=halo_mode,
                    )
                elif action == "next_outer_item":
                    _, _, outers = _partition_wardrobe(w_items)
                    n_outer_choices = (len(outers) + 1) if (use_wardrobe and outers) else 2
                    outer_idx = (outer_idx + 1) % n_outer_choices
                    outfit_label = _load_outfit(
                        renderer,
                        active_profile,
                        preset_idx,
                        top_idx,
                        w_items,
                        bottom_idx,
                        outer_idx,
                        use_wardrobe,
                        halo_garment,
                        halo_groomed=halo_groomed,
                        halo_only=halo_mode,
                    )
            # Cap the loop at render.target_fps even with vsync: on a 144 Hz screen vsync alone let
            # the loop run at 144 FPS, which holds the GIL and slows the pose thread (camera is 30 FPS).
            sleep_s = target_period - (time.perf_counter() - loop_start)
            if sleep_s > 0.001:
                time.sleep(sleep_s)
    finally:
        log.info(
            "Tracking: frames=%d no_body=%d (%.1f%%) fading=%d (%.1f%%) | garments drawn/hidden: %s",
            frames_total,
            frames_no_body,
            100.0 * frames_no_body / max(frames_total, 1),
            frames_fading,
            100.0 * frames_fading / max(frames_total, 1),
            ", ".join(f"{k} {d}/{h}" for k, (d, h) in renderer.garment_stats.items()),
        )
        sync_worker.stop()
        renderer.close()
    return render_times


def _run_cv2_loop(
    cfg: dict[str, Any],
    frame_source: FrameSource,
    worker: InferenceWorker,
    calibrator: BodyCalibrator,
    profile_path: Path,
    duration_s: float,
) -> collections.deque[float]:
    render_times: collections.deque[float] = collections.deque(maxlen=60)
    last_frame: np.ndarray | None = None
    t0 = time.perf_counter()
    last_log_t = t0
    target_period = 1.0 / max(int(cfg["render"]["target_fps"]), 1)
    try:
        while True:
            loop_start = time.perf_counter()
            now_s = loop_start - t0
            if duration_s > 0.0 and now_s >= duration_s:
                break
            item = frame_source.read()
            if item is not None:
                last_frame = item[1]
                worker.submit(item[0], item[1], now_s)
            state, pose_fps, p50_ms, p95_ms = worker.latest(now_s)
            _handle_calibration(calibrator, state, profile_path, worker)
            if last_frame is not None:
                r_fps = _display_frame(
                    last_frame, state, render_times, (pose_fps, p50_ms, p95_ms), calibrator, now_s, loop_start
                )
                if loop_start - last_log_t >= 1.0:
                    log.debug("perf render=%.1f pose=%.1f p50=%.1f p95=%.1f", r_fps, pose_fps, p50_ms, p95_ms)
                    last_log_t = loop_start
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                calibrator.start(now_s)
            elif key == ord("r"):
                worker.request_reset()
            sleep_s = target_period - (time.perf_counter() - loop_start)
            if sleep_s > 0.001:
                time.sleep(sleep_s)
    finally:
        cv2.destroyAllWindows()
    return render_times


def run_app(
    cfg: dict[str, Any],
    source_override: str | None = None,
    duration_s: float = 0.0,
    mode: str = "gl",
    enable_remote_sync: bool = True,
    halo_garment: list[Path] | None = None,
    halo_wardrobe: HaloWardrobe | None = None,
    halo_rescan: Callable[[], HaloWardrobe] | None = None,
    input_watcher: WardrobeInputWatcher | None = None,
) -> int:
    """Start capture + inference threads and run the selected display loop ('gl' or 'cv2')."""
    frame_source, tracker, worker, calibrator, profile_path = _setup_pipeline(cfg, source_override)
    if input_watcher is not None:
        input_watcher.start()
    frame_source.start()
    worker.start()
    render_times: collections.deque[float] = collections.deque(maxlen=60)
    try:
        if mode == "cv2":
            render_times = _run_cv2_loop(cfg, frame_source, worker, calibrator, profile_path, duration_s)
        else:
            render_times = _run_gl_loop(
                cfg,
                frame_source,
                worker,
                calibrator,
                profile_path,
                duration_s,
                enable_remote_sync,
                halo_garment,
                halo_wardrobe,
                halo_rescan,
                input_watcher,
            )
    finally:
        _, pose_fps, p50_ms, p95_ms = worker.latest()
        log.info(
            "Session summary (%s): render_fps=%.1f pose_fps=%.1f infer_p50=%.1fms infer_p95=%.1fms",
            mode,
            _compute_fps(render_times),
            pose_fps,
            p50_ms,
            p95_ms,
        )
        if worker.segmentation is not None:
            st = worker.segmentation.stats()
            log.info(
                "Segmentation summary (%s): seg_p50=%.1fms seg_p95=%.1fms processed=%d dropped=%d "
                "label_p50=%.2fms label_p95=%.2fms",
                worker.segmentation.schedule,
                st["seg_p50_ms"],
                st["seg_p95_ms"],
                int(st["seg_processed"]),
                int(st["seg_dropped"]),
                st["label_p50_ms"],
                st["label_p95_ms"],
            )
        if input_watcher is not None:
            input_watcher.stop()
        worker.stop()
        frame_source.stop()
        tracker.close()
    return 0


def apply_runtime_settings(cfg: dict[str, Any], switch_ms_override: float | None = None) -> float:
    """Apply process-wide runtime settings; returns the active GIL switch interval in milliseconds.

    `runtime.gil_switch_interval_ms` (null = Python default 5 ms). The render loop holds the GIL inside
    moderngl calls, which starves the inference thread; a shorter interval hands the GIL over sooner
    (measured 2026-12-08, docs/DECISIONS.md D-019). Opt-in until approved.
    """
    value = switch_ms_override
    if value is None:
        value = cfg.get("runtime", {}).get("gil_switch_interval_ms")
    if value is not None:
        if float(value) <= 0.0:
            raise ValueError("runtime.gil_switch_interval_ms must be > 0")
        sys.setswitchinterval(float(value) / 1000.0)
    return sys.getswitchinterval() * 1000.0


def apply_segmentation_override(cfg: dict[str, Any], choice: str) -> dict[str, Any]:
    """Apply the `--segmentation` CLI choice to the merged config (in place) and return it."""
    if choice == "config":
        return cfg
    seg = cfg.setdefault("segmentation", {})
    seg["enabled"] = choice != "off"
    if choice in ("thread", "inline"):
        seg["use_class_model"] = True
        seg["schedule"] = choice
    elif choice == "geometry":
        seg["use_class_model"] = False
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AR Virtual Try-On Mirror")
    ap.add_argument("--profile", default="laptop", help="Config profile name under config/<profile>.yaml")
    ap.add_argument("--source", default=None, help="Override camera.source (webcam index, URL, or video)")
    ap.add_argument("--mode", choices=("gl", "cv2"), default="gl", help="Renderer mode: gl (3D) or cv2 (2D)")
    ap.add_argument("--duration", type=float, default=0.0, help="Auto-exit after N seconds (0 = manual)")
    ap.add_argument(
        "--standalone",
        action="store_true",
        help="Run local standalone AR mode without Supabase construction or network synchronization",
    )
    ap.add_argument(
        "--segmentation",
        choices=("config", "off", "thread", "inline", "geometry"),
        default="config",
        help="Override body segmentation: off, thread/inline (multiclass model), geometry (pose mask only)",
    )
    ap.add_argument(
        "--gil-switch-ms",
        type=float,
        default=None,
        help="Override runtime.gil_switch_interval_ms (Python thread switch interval, milliseconds)",
    )
    ap.add_argument(
        "--halo-garment",
        type=Path,
        action="append",
        default=None,
        help="Wear a photo-reconstructed garment folder data/wardrobe/<item_id>/ (repeat for top + bottom)",
    )
    ap.add_argument(
        "--outfits",
        nargs="?",
        type=Path,
        const=WARDROBE_OUTFITS_DEFAULT,
        default=None,
        help="Hand-made outfit list (default data/wardrobe/outfits.json if present; otherwise automatic: "
        "tops on the jeans, dresses alone). Photo outfits are the default mode anyway",
    )
    ap.add_argument(
        "--demo",
        action="store_true",
        help="Show the built-in demo/phone-wardrobe garments instead of your photo garments",
    )
    args = ap.parse_args(argv)
    if (args.halo_garment is not None or args.outfits is not None) and args.mode != "gl":
        ap.error("--halo-garment/--outfits need the 3D renderer (--mode gl)")
    if sum(x for x in (args.halo_garment is not None, args.outfits is not None, args.demo)) > 1:
        ap.error("use only one of --halo-garment, --outfits, --demo")

    cfg = apply_segmentation_override(load_config(args.profile), args.segmentation)
    logging.basicConfig(
        level=getattr(logging, str(cfg["logging"]["level"]).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    switch_ms = apply_runtime_settings(cfg, args.gil_switch_ms)
    log.info("Python thread switch interval: %.2f ms", switch_ms)
    halo_wardrobe: HaloWardrobe | None = None
    halo_rescan: Callable[[], HaloWardrobe] | None = None
    input_watcher: WardrobeInputWatcher | None = None
    if args.mode == "gl" and not args.demo and args.halo_garment is None:
        # Default: the user's photo garments. New/changed photo folders are built first (offline,
        # separate process, before the window opens), then watched while the mirror runs.
        outfits_file = None if args.outfits in (None, WARDROBE_OUTFITS_DEFAULT) else args.outfits
        if outfits_file is not None and not outfits_file.is_file():
            ap.error(f"outfits file not found: {outfits_file}")
        input_watcher = WardrobeInputWatcher(WARDROBE_INPUTS_DIR, WARDROBE_DIR)
        if input_watcher.needs_build():
            log.info("Building garments from new or changed photos in %s ...", WARDROBE_INPUTS_DIR)
            input_watcher.build_now()

        def halo_rescan() -> HaloWardrobe:
            return scan_halo_wardrobe(WARDROBE_DIR, outfits_file)

        try:
            halo_wardrobe = halo_rescan()
        except ValueError as exc:
            ap.error(str(exc))
        has_inputs = WARDROBE_INPUTS_DIR.is_dir() and any(p.is_dir() for p in WARDROBE_INPUTS_DIR.iterdir())
        if halo_wardrobe.outfits() or has_inputs or args.outfits is not None:
            log.info(
                "Photo outfits (G = next, 2 = next bottom, B = groomed/raw): %s",
                ", ".join(o.name for o in halo_wardrobe.outfits()) or "none wearable yet",
            )
        else:
            log.warning(
                "No photo garments yet: put a front and a back photo in %s/<item_name>/ "
                "(e.g. tshirt_002, jeans_002). Showing the demo garments.",
                WARDROBE_INPUTS_DIR,
            )
            halo_wardrobe = None  # demo garments until the first photo garment is ready
    return run_app(
        cfg,
        source_override=args.source,
        duration_s=args.duration,
        mode=args.mode,
        enable_remote_sync=not args.standalone,
        halo_garment=args.halo_garment,
        halo_wardrobe=halo_wardrobe,
        halo_rescan=halo_rescan,
        input_watcher=input_watcher,
    )


if __name__ == "__main__":
    raise SystemExit(main())
