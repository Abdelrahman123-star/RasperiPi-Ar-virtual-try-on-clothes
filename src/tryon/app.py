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
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tryon.body import (
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    SKELETON_EDGES,
    BodyCalibrator,
    BodyProfile,
    BodyShape,
    BodyState,
    blend_body_states,
    compute_focal_px,
    create_body_model,
    create_calibrator,
)
from tryon.camera import FrameSource
from tryon.capture import save_in_background
from tryon.config import PROJECT_ROOT, load_config
from tryon.depth_body import SensorDistance, SideDepth, outline_depth_mm, side_half_depth_m, torso_depth_m
from tryon.fit_watch import LIVE_KEYS, LiveBodyMeasure, OutfitLoader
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
from tryon.garments.halo_outfits import HaloOutfit, HaloWardrobe, scan_halo_wardrobe, usable_item
from tryon.garments.input_watcher import WardrobeInputWatcher
from tryon.gestures import Countdown, HandButtons
from tryon.guide import Advice, DressGate, GuideBanner, GuidedSetup, PositionGuide, turn_deg
from tryon.guide_overlay import ScreenNotice, draw_hints
from tryon.inference import InferenceWorker
from tryon.pose import PoseTracker, create_pose_tracker
from tryon.reconstruct.pipeline import WARDROBE_DIR, WARDROBE_INPUTS_DIR
from tryon.reconstruct.report import notice_line
from tryon.render import ModernGLRenderer, create_renderer
from tryon.render.occlusion import arm_front_mask
from tryon.segmentation import create_segmentation_pipeline
from tryon.ui.debug import DebugInput, LogRing, diagnose, write_report
from tryon.ui.studio import StudioUI, Tick, depth_picture
from tryon.wardrobe import (
    WardrobeItem,
    WardrobeSyncWorker,
    create_supabase_repository_from_env,
)
from tryon.wardrobe.photos import PhotoSyncWorker, create_photo_sync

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


def _outfit_label(layered: list[tuple[Any, Any]]) -> str:
    return " / ".join(m.name for m, _ in sorted(layered, key=lambda h: h[0].layer)) or "no garments yet"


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
        return _outfit_label(layered)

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


def _catalog_folders(wardrobe: HaloWardrobe | None) -> list[Path]:
    if wardrobe is None:
        return []
    folders = [*wardrobe.tops, *wardrobe.bottoms, *wardrobe.dresses]
    for outfit in wardrobe.file_outfits or ():
        folders.extend(outfit.items)
    return folders


def _camera_label(source: int | str) -> str:
    text = str(source)
    if text.lower().startswith("kinect"):
        return "Kinect v1"
    if text.isdigit():
        return f"Webcam {text}"
    return "Network camera" if "://" in text else f"Video file {Path(text).name}"


def _settings_info(
    cfg: dict[str, Any],
    frame_source: FrameSource,
    frame_bgr: np.ndarray | None,
    depth_mm: np.ndarray | None,
    fps: tuple[float, float, float],
    p50_ms: float,
    state: BodyState | None,
) -> tuple[tuple[str, str], ...]:
    camera_fps, render_fps, pose_fps = fps
    size = f"{frame_bgr.shape[1]} x {frame_bgr.shape[0]}" if frame_bgr is not None else "no picture"
    if depth_mm is None:
        depth = "Off"
    else:
        depth = f"On ({100 * np.count_nonzero(depth_mm[::4, ::4]) / depth_mm[::4, ::4].size:.0f}% of pixels)"
    return (
        ("Camera", _camera_label(frame_source.source)),
        ("Input", size),
        ("Camera FPS", f"{camera_fps:.0f}"),
        ("Tracking FPS", f"{pose_fps:.0f}  ({p50_ms:.0f} ms)"),
        ("Screen FPS", f"{render_fps:.0f}"),
        ("Depth sensor", depth),
        ("Field of view", f"{float(cfg['camera']['fov_horizontal_deg']):.0f} deg"),
        ("Mirrored", "Yes" if frame_source.mirror else "No"),
        ("Person", f"{state.depth_m:.1f} m away" if state is not None else "nobody"),
    )


_JOINTS_SEEN = (
    (LEFT_SHOULDER, "left shoulder"),
    (RIGHT_SHOULDER, "right shoulder"),
    (LEFT_HIP, "left hip"),
    (RIGHT_HIP, "right hip"),
)
_LEGS_SEEN = ((LEFT_KNEE, "left knee"), (RIGHT_KNEE, "right knee"))
_PROFILE_ROWS = (
    ("Shoulder width", "shoulder_width_m", False),
    ("Torso length", "torso_length_m", False),
    ("Chest half width", "chest_half_width_m", True),
    ("Chest half depth", "chest_half_depth_m", True),
    ("Waist half width", "waist_half_width_m", True),
    ("Hip half width", "hip_half_width_m", True),
    ("Neck width", "neck_width_m", True),
    ("Upper arm radius", "upper_arm_radius_m", True),
    ("Shoulder top above joint", "shoulder_rise_m", True),
)


def _wardrobe_problems() -> tuple[tuple[str, str], ...]:
    """Photo folders that cannot be worn, and why (reads the disk: call on changes only)."""
    names = {
        p.name
        for root in (WARDROBE_DIR, WARDROBE_INPUTS_DIR)
        if root.is_dir()
        for p in root.iterdir()
        if p.is_dir()
    }
    found = []
    for name in sorted(names):
        category, reason = usable_item(WARDROBE_DIR / name)
        if category is None:
            found.append((name, reason))
    return tuple(found)


def _collect_debug(
    *,
    cfg: dict[str, Any],
    frame_source: FrameSource,
    frame_size: tuple[int, int] | None,
    depth_mm: np.ndarray | None,
    camera_fps: float,
    frame_age_s: float,
    raw_state: BodyState | None,
    pose: tuple[float, float, float],
    guide: PositionGuide,
    setup: GuidedSetup,
    calibrator: BodyCalibrator,
    profile: BodyProfile,
    profile_origin: str,
    wardrobe: HaloWardrobe | None,
    skipped: tuple[tuple[str, str], ...],
    building: bool,
    worn: list[Path] | None,
    loading: bool,
    renderer: ModernGLRenderer,
    dress_alpha: float,
    frames: tuple[int, int, int],
    render_fps: float,
    wardrobe_status: str,
    photo_status: str,
    logs: tuple[str, ...],
    front_mask: bool,
) -> DebugInput:
    pose_fps, p50, p95 = pose
    total, no_body, fading = frames
    worn_names = tuple(p.name for p in worn or ())
    bottoms = {p.name for p in wardrobe.bottoms} if wardrobe is not None else set()
    watch = _JOINTS_SEEN + (_LEGS_SEEN if bottoms & set(worn_names) else ())
    low: tuple[str, ...] = ()
    if raw_state is not None:
        low = tuple(label for idx, label in watch if raw_state.visibility[idx] < 0.5)
    valid = None
    if depth_mm is not None:
        sample = depth_mm[::4, ::4]
        valid = 100.0 * np.count_nonzero(sample) / max(sample.size, 1)
    fields = tuple(
        (
            label,
            float(getattr(profile, key)),
            float(getattr(profile, key)) > 0 if depth_only else profile_origin in ("measured", "saved"),
        )
        for label, key, depth_only in _PROFILE_ROWS
    )
    advice = guide.advice
    return DebugInput(
        camera_label=_camera_label(frame_source.source),
        frame_size=frame_size,
        camera_fps=camera_fps,
        frame_age_s=frame_age_s,
        mirrored=frame_source.mirror,
        depth_expected=bool(cfg["camera"].get("depth", False)),
        depth_valid_pct=valid,
        person=raw_state is not None,
        confidence=raw_state.tracking_confidence if raw_state is not None else 0.0,
        pose_fps=pose_fps,
        pose_p50_ms=p50,
        pose_p95_ms=p95,
        low_joints=low,
        facing_front=raw_state.facing_front if raw_state is not None else False,
        turn_deg=turn_deg(raw_state) if raw_state is not None else 0.0,
        distance_m=raw_state.depth_m if raw_state is not None else None,
        advice=advice.name,
        advice_text=advice.value[0] + (f" ({advice.value[1]})" if advice.value[1] else ""),
        guide_ready=guide.ready,
        hide_without_hips=bool(cfg.get("guide", {}).get("dress_only_with_hips", False)),
        setup_step=setup.step.value,
        dressed=setup.dressed,
        estimated=setup.estimated,
        measuring=calibrator.active,
        profile_origin=profile_origin,
        profile=fields,
        halo_mode=wardrobe is not None,
        tops=len(wardrobe.tops) if wardrobe is not None else 0,
        bottoms=len(wardrobe.bottoms) if wardrobe is not None else 0,
        dresses=len(wardrobe.dresses) if wardrobe is not None else 0,
        skipped=skipped,
        building=building,
        worn=worn_names,
        loading=loading,
        draw_stats=renderer.garment_stats,
        visibility=dress_alpha,
        no_body_pct=100.0 * no_body / max(total, 1),
        fading_pct=100.0 * fading / max(total, 1),
        long_sleeves=renderer.has_long_sleeves,
        view_mode=renderer.view_mode,
        occluders=renderer.occluders_enabled,
        mask_clipping=renderer.mask_clipping,
        front_mask=front_mask,
        render_fps=render_fps,
        wardrobe_status=wardrobe_status,
        photo_status=photo_status,
        logs=logs,
    )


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
    photo_status: Callable[[], str] | None = None,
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
    # Each new person is walked through position, facing, arms and measuring (see guide.GuidedSetup).
    # The measurement is kept in memory only.
    setup = GuidedSetup(frame_source.mirror)
    was_estimated = False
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
    loader = OutfitLoader()

    def show_outfit() -> None:
        """Put the current selection on. Photo garments are built on a worker thread (no freeze)."""
        nonlocal outfit_label
        if halo_mode:
            wanted = list(preview) if preview is not None else halo_garment or []
            loader.request(wanted, halo_groomed, active_profile)
            return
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
    notice = ScreenNotice()
    # Large "step back" / "hold still" text for the person; there is no keyboard at a mirror.
    guide = PositionGuide(frame_source.mirror)
    show_guide = bool(cfg.get("guide", {}).get("enabled", True))
    banner = GuideBanner()
    sensor_distance = SensorDistance()
    side_depth = SideDepth()  # chest depth, read the first time the person turns sideways
    # After the first measurement the body keeps being measured from the camera; settled new sizes
    # refit the photo clothes on a worker thread (fit_watch.py).
    live_measure = LiveBodyMeasure()
    dress_gate = DressGate(
        bool(cfg.get("guide", {}).get("dress_only_with_hips", False)), alpha=0.0 if show_guide else 1.0
    )
    ui_layer: np.ndarray | None = None
    shown: BodyState | None = None  # the state the clothes were last drawn with
    ui = StudioUI(PROJECT_ROOT / "data" / "saved_outfits.json") if cfg.get("ui", {}).get("enabled") else None
    hand_buttons = None
    if ui is None and cfg.get("guide", {}).get("hand_buttons", True):
        hand_buttons = HandButtons()
    if ui is not None:
        ui.set_catalog(_catalog_folders(halo_wardrobe))
        renderer.overlay_full_window = True
    preview: tuple[Path, ...] | None = None  # clothes being tried by pointing at them in the wardrobe
    ui_shape = "Auto"
    ui_info: tuple[tuple[str, str], ...] = ()
    log_ring = LogRing()
    skipped = _wardrobe_problems()
    ui_checks: tuple = ()
    profile_origin = "saved" if loaded_profile is not None else "default"
    if ui is not None:
        logging.getLogger().addHandler(log_ring)
    ui_info_t = -1e9
    ui_checks_t = -1e9
    camera_frames = 0
    camera_fps = 0.0
    last_frame_t = t0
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
                last_frame_t = loop_start
                camera_frames += 1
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
            new_prof = None
            if setup.update(guide, raw_state, calibrator, now_s):
                new_prof = _handle_calibration(
                    calibrator,
                    raw_state,
                    profile_path,
                    worker,
                    persist=not setup.running,
                    depth_mm=depth_mm,
                    focal_px=focal_px,
                )
            if new_prof is not None or (setup.running and not calibrator.active):
                setup.finished(new_prof, now_s)
                if new_prof is not None:
                    profile_origin = "measured"
                if new_prof is None:
                    log.info("Auto-calibration: %s", calibrator.status_message)
            if setup.estimated and not was_estimated:
                # could not be measured: a default body, plus whatever was already seen live
                log.info("Could not measure this person: using an estimated size")
                new_prof = default_body_profile()
                profile_origin = "estimated"
                worker.set_profile(new_prof)
            was_estimated = setup.estimated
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
            ready_outfit = loader.poll()
            if ready_outfit is not None:
                layered, fitted_to, same_clothes = ready_outfit
                renderer.set_garments(
                    [(m, t.dominant_color, t) for m, t in layered], fitted_to, keep_textures=same_clothes
                )
                outfit_label = _outfit_label(layered)
            if guide.advice is Advice.NOBODY and not guide.ready:
                live_measure.reset()  # they left: the next person starts from their own measurement
            elif halo_mode and new_prof is None and not calibrator.active and halo_garment:
                live_measure.update(raw_state, depth_mm, focal_px)
                found = None if loader.busy else live_measure.refined(active_profile, side_depth.done)
                if found is not None:
                    active_profile = found[0]
                    show_outfit()
                    log.info("Refitting the clothes to sizes measured live: %s", ", ".join(found[1]))
            if new_prof is not None:
                active_profile = new_prof
                show_outfit()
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
                    kept = [p for p in halo_garment or [] if p.name in new_wardrobe.item_names]
                    if ui is None or not kept:
                        halo_garment, _ = _pick_halo_outfit(halo_outfits, halo_outfit_idx)
                    else:  # the person chose these; new clothes are offered, not put on
                        halo_garment = kept
                    if ui is not None:
                        ui.set_catalog(_catalog_folders(new_wardrobe))
                        skipped = _wardrobe_problems()
                        ui.announce(sorted(new_wardrobe.item_names - old_names))
                    show_outfit()
            cur_items, cur_ver, w_status = sync_worker.snapshot()
            if cur_ver != last_w_ver:
                w_items, last_w_ver = cur_items, cur_ver
                show_outfit()
            if last_item is not None:
                frames_total += 1
                if state is None:
                    frames_no_body += 1
                elif state.tracking_confidence < 0.999:
                    frames_fading += 1
                building = input_watcher is not None and input_watcher.building
                if ui_blank is None or ui_layer is None or ui_blank.shape[:2] != last_item[1].shape[:2]:
                    ui_blank = np.zeros((*last_item[1].shape[:2], 4), np.uint8)
                    ui_layer = np.zeros_like(ui_blank)
                base = ui_blank
                video = last_item[1]
                if ui is not None:
                    if ui.camera_view == "Depth":
                        video = depth_picture(depth_mm, size)
                    elif ui.camera_view == "Skeleton" and state is not None:
                        video = video.copy()
                        draw_skeleton(video, state)
                    elif (
                        show_guide
                        and raw_state is not None
                        and not setup.dressed
                        and setup.step.name in ("POSITION", "ARMS")
                    ):
                        video = video.copy()
                        draw_hints(video, setup.step, guide.advice, raw_state, 0.0)
                elif show_guide and not countdown.running:
                    ui_layer.fill(0)
                    progress = calibrator.progress(now_s)
                    if draw_hints(ui_layer, setup.step, guide.advice, raw_state, progress):
                        base = ui_layer
                if ui is None:
                    screen = notice.apply(base, now_s, "Preparing new clothes..." if building else "")
                else:
                    if loop_start - ui_info_t >= 0.5:
                        if ui_info_t > 0:
                            camera_fps = camera_frames / (loop_start - ui_info_t)
                        camera_frames, ui_info_t = 0, loop_start
                        rates = (camera_fps, _compute_fps(render_times), pose_fps)
                        ui_info = _settings_info(
                            cfg, frame_source, last_item[1], depth_mm, rates, p50_ms, state
                        )
                    if ui.screen in ("settings", "debug") and loop_start - ui_checks_t >= 0.5:
                        ui_checks_t = loop_start
                        ui_checks = tuple(
                            diagnose(
                                _collect_debug(
                                    cfg=cfg,
                                    frame_source=frame_source,
                                    frame_size=size,
                                    depth_mm=depth_mm,
                                    camera_fps=camera_fps,
                                    frame_age_s=loop_start - last_frame_t,
                                    raw_state=raw_state,
                                    pose=(pose_fps, p50_ms, p95_ms),
                                    guide=guide,
                                    setup=setup,
                                    calibrator=calibrator,
                                    profile=active_profile,
                                    profile_origin=profile_origin,
                                    wardrobe=halo_wardrobe,
                                    skipped=skipped,
                                    building=building,
                                    worn=halo_garment,
                                    loading=loader.busy,
                                    renderer=renderer,
                                    dress_alpha=dress_gate.alpha,
                                    frames=(frames_total, frames_no_body, frames_fading),
                                    render_fps=_compute_fps(render_times),
                                    wardrobe_status=w_status,
                                    photo_status=photo_status()
                                    if photo_status is not None
                                    else "not running",
                                    logs=log_ring.lines(),
                                    front_mask=depth_mm is not None and state is not None,
                                )
                            )
                        )
                    text = setup.text(guide, calibrator, now_s) if show_guide else ("", "")
                    command, screen, ui_changed = ui.update(
                        Tick(
                            now_s=now_s,
                            size=renderer.framebuffer_size(),
                            state=raw_state,
                            nobody=show_guide and guide.advice is Advice.NOBODY and not guide.ready,
                            dressed=not show_guide or setup.dressed,
                            positioning=setup.step.name == "POSITION",
                            measuring=calibrator.active,
                            message=text,
                            progress=calibrator.progress(now_s) if calibrator.active else 0.0,
                            frame_age_s=loop_start - last_frame_t,
                            mouse=renderer.pop_mouse(),
                            worn=tuple(halo_garment or ()),
                            info=ui_info,
                            checks=ui_checks,
                            toast="Preparing new clothes..." if building else "",
                        )
                    )
                    if command is not None and command[0] == "wear":
                        halo_garment, preview, halo_mode = list(command[1]), None, True
                        show_outfit()
                    elif command is not None and command[0] == "report":
                        path = write_report(ui_checks, PROJECT_ROOT / "data" / "debug")
                        log.info("Debug report written to %s", path)
                        ui.show_toast(f"Saved: data/debug/{path.name}", now_s, 6.0)
                    elif command is not None and command[0] == "measure":
                        calibrator.start(now_s)
                        setup.running = False
                    elif ui.preview != preview:
                        preview = ui.preview
                        show_outfit()
                    if ui.shape != ui_shape:
                        ui_shape = ui.shape
                        renderer.set_window_shape(ui_shape)
                    fb_w, fb_h = renderer.framebuffer_size()
                    renderer.cover = fb_h > fb_w
                if hand_buttons is not None:
                    # only for someone who is standing well and has been measured
                    # hidden while counting down, so that posing cannot press anything
                    if guide.ready and setup.dressed and not calibrator.active and not countdown.running:
                        hand_buttons.set_choices(_button_choices(halo_mode, halo_wardrobe))
                        pressed = hand_buttons.update(raw_state, now_s, size)
                        screen = hand_buttons.draw(screen)
                    else:
                        hand_buttons.reset()
                if countdown.running:
                    screen = banner.apply(screen, countdown.text(now_s), "Take your pose")
                elif show_guide and ui is None:
                    screen = banner.apply(screen, *setup.text(guide, calibrator, now_s))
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
                # hidden until the setup is done and the clothes for this person are built
                dressed = not show_guide or (setup.dressed and (dress_gate.alpha > 0 or not loader.busy))
                visible = dress_gate.update(guide.advice, dt_loop, dressed)
                drawn = shown if ui is None or ui.camera_view != "Depth" else None
                if drawn is not None and visible < 1.0:
                    drawn = replace(drawn, tracking_confidence=drawn.tracking_confidence * visible)
                if ui is None:
                    renderer.set_overlay(None if screen is ui_blank else screen, new_frame=item is not None)
                else:
                    renderer.set_overlay(screen, new_frame=ui_changed)
                renderer.render_frame(last_item[0], video, drawn)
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
                        if ui is not None:
                            ui.show_toast("Snapshot saved", now_s)
                    else:
                        notice.show("Nobody to photograph", now_s=now_s)
                        if ui is not None:
                            ui.show_toast("Nobody in the picture", now_s)
                elif action == "calibrate":
                    calibrator.start(now_s)
                    setup.running = False  # manual C: saved to disk as before
                elif action == "reset":
                    worker.request_reset()
                    displayed_state = None
                elif action == "toggle_groom" and halo_garment:
                    # before/after demo: groomed photo garment vs the raw photo texture
                    halo_groomed = not halo_groomed
                    log.info("Photo garments: %s", "groomed" if halo_groomed else "raw photo")
                    show_outfit()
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
                    show_outfit()
                elif action == "next_outfit":
                    use_wardrobe = False
                    preset_idx = (preset_idx + 1) % len(_TEXTURE_PRESETS)
                    show_outfit()
                elif action == "next_top":
                    use_wardrobe = False
                    n_tops = max(len(discover_glb_garments()), len(_TOP_TYPES))
                    top_idx = (top_idx + 1) % n_tops
                    show_outfit()
                elif action == "next_top_item":
                    use_wardrobe = True
                    top_idx += 1
                    show_outfit()
                elif action == "next_bottom_item":
                    use_wardrobe = True
                    bottom_idx += 1
                    show_outfit()
                elif action == "next_outer_item":
                    _, _, outers = _partition_wardrobe(w_items)
                    n_outer_choices = (len(outers) + 1) if (use_wardrobe and outers) else 2
                    outer_idx = (outer_idx + 1) % n_outer_choices
                    show_outfit()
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
    photo_status: Callable[[], str] | None = None,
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
                photo_status,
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


PHONE_PHOTOS_STATE = PROJECT_ROOT / "data" / "cache" / "phone_photos.json"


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
    photo_worker: PhotoSyncWorker | None = None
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
        photo_sync = (
            None
            if args.standalone
            else create_photo_sync(WARDROBE_INPUTS_DIR, WARDROBE_DIR, PHONE_PHOTOS_STATE)
        )
        if photo_sync is not None:
            photo_worker = PhotoSyncWorker(photo_sync)
            photo_worker.start()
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
        photo_status=(lambda: photo_worker.status) if photo_worker is not None else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
