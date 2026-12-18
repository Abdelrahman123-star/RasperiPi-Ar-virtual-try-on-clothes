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
    default_body_profile,
)
from tryon.garments.halo_outfits import HaloOutfit, HaloWardrobe, scan_halo_wardrobe, usable_item
from tryon.garments.input_watcher import WardrobeInputWatcher
from tryon.guide import Advice, DressGate, GuidedSetup, PositionGuide, turn_deg
from tryon.guide_overlay import draw_hints
from tryon.inference import InferenceWorker
from tryon.platform import cpu_health
from tryon.pose import PoseTracker, create_pose_tracker
from tryon.reconstruct.pipeline import WARDROBE_DIR, WARDROBE_INPUTS_DIR
from tryon.render import ModernGLRenderer, create_renderer
from tryon.render.occlusion import arm_front_mask
from tryon.segmentation import create_segmentation_pipeline
from tryon.ui.debug import DebugInput, LogRing, diagnose, write_report
from tryon.ui.studio import StudioUI, Tick, depth_picture
from tryon.wardrobe.photos import PhotoSyncWorker, create_photo_sync

log = logging.getLogger(__name__)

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


def _outfit_label(layered: list[tuple[Any, Any]]) -> str:
    return " / ".join(m.name for m, _ in sorted(layered, key=lambda h: h[0].layer)) or "no garments yet"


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
) -> str:
    mode = renderer.view_mode.capitalize()
    occ = "ON" if renderer.occluders_enabled else "OFF"
    msk = "ON" if renderer.mask_clipping else "OFF"
    if state is not None:
        face = "F" if state.facing_front else "B"
        pose_txt = f"Yaw {math.degrees(state.yaw):+5.1f}d({face}) Z {state.depth_m:.2f}m"
    else:
        pose_txt = "No pose"
    cal_txt = f"Cal {int(calibrator.progress(now_s) * 100)}%" if calibrator.active else "[C]al [Q]uit"
    return (
        f"AR Mirror | R:{r_fps:4.1f} P:{pose_fps:4.1f} | {pose_txt} | "
        f"{mode}({outfit_label}) Occ:{occ} Mask:{msk} | {cal_txt}"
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
    temp, problems = cpu_health()
    pi_rows = (("Pi temperature", f"{temp:.0f} C" + (f" ({problems})" if problems else "")),) if temp else ()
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
        *pi_rows,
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
        cpu_temp_c=cpu_health()[0],
        cpu_problems=cpu_health()[1],
        photo_status=photo_status,
        logs=logs,
    )


def _run_gl_loop(
    cfg: dict[str, Any],
    frame_source: FrameSource,
    worker: InferenceWorker,
    calibrator: BodyCalibrator,
    profile_path: Path,
    duration_s: float,
    halo_wardrobe: HaloWardrobe,
    halo_rescan: Callable[[], HaloWardrobe] | None = None,
    input_watcher: WardrobeInputWatcher | None = None,
    photo_status: Callable[[], str] | None = None,
) -> collections.deque[float]:
    renderer = create_renderer(cfg)
    # The clothes come from the phone photos. The first outfit is worn at the start; after that the
    # person picks from the wardrobe screen. Outfits are built on a worker thread, never per frame.
    halo_outfits: list[HaloOutfit] = halo_wardrobe.outfits()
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
    outfit_label = "no garments yet"
    preview: tuple[Path, ...] | None = None  # clothes being tried by pointing at them in the wardrobe
    loader = OutfitLoader()

    def show_outfit() -> None:
        """Put the current selection on. Photo garments are built on a worker thread (no freeze)."""
        wanted = list(preview) if preview is not None else halo_garment or []
        loader.request(wanted, halo_groomed, active_profile)

    show_outfit()
    render_times: collections.deque[float] = collections.deque(maxlen=60)
    last_item: tuple[int, np.ndarray] | None = None
    displayed_state: BodyState | None = None
    t0 = time.perf_counter()
    prev_loop_t = t0
    last_title_t = t0
    target_period = 1.0 / max(int(cfg["render"]["target_fps"]), 1)
    smooth_tau = float(cfg["smoothing"].get("render_smooth_tau_s", 0.022))
    # Large "step back" / "hold still" text for the person; there is no keyboard at a mirror.
    guide = PositionGuide(frame_source.mirror)
    show_guide = bool(cfg.get("guide", {}).get("enabled", True))
    sensor_distance = SensorDistance()
    side_depth = SideDepth()  # chest depth, read the first time the person turns sideways
    # After the first measurement the body keeps being measured from the camera; settled new sizes
    # refit the photo clothes on a worker thread (fit_watch.py).
    live_measure = LiveBodyMeasure()
    dress_gate = DressGate(
        bool(cfg.get("guide", {}).get("dress_only_with_hips", False)), alpha=0.0 if show_guide else 1.0
    )
    shown: BodyState | None = None  # the state the clothes were last drawn with
    ui = StudioUI(PROJECT_ROOT / "data" / "saved_outfits.json")
    ui.set_catalog(_catalog_folders(halo_wardrobe))
    renderer.overlay_full_window = True
    ui_shape = "Auto"
    ui_info: tuple[tuple[str, str], ...] = ()
    log_ring = LogRing()
    skipped = _wardrobe_problems()
    ui_checks: tuple = ()
    profile_origin = "saved" if loaded_profile is not None else "default"
    logging.getLogger().addHandler(log_ring)
    ui_info_t = -1e9
    ui_checks_t = -1e9
    camera_frames = 0
    camera_fps = 0.0
    last_frame_t = t0
    try:
        while not renderer.should_close():
            loop_start = time.perf_counter()
            dt_loop = max(loop_start - prev_loop_t, 1e-4)
            prev_loop_t = loop_start
            now_s = loop_start - t0
            if duration_s > 0.0 and now_s >= duration_s:
                break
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
            elif new_prof is None and not calibrator.active and halo_garment:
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
                    old_names = halo_wardrobe.item_names
                    for name in sorted(new_wardrobe.item_names - old_names):
                        log.info("New garment ready: %s", name)
                    halo_wardrobe = new_wardrobe
                    kept = [p for p in halo_garment or [] if p.name in new_wardrobe.item_names]
                    if kept:  # the person chose these; new clothes are offered, not put on
                        halo_garment = kept
                    else:
                        halo_garment, _ = _pick_halo_outfit(new_wardrobe.outfits(), 0)
                    ui.set_catalog(_catalog_folders(new_wardrobe))
                    skipped = _wardrobe_problems()
                    ui.announce(sorted(new_wardrobe.item_names - old_names))
                    show_outfit()
            if last_item is not None:
                frames_total += 1
                if state is None:
                    frames_no_body += 1
                elif state.tracking_confidence < 0.999:
                    frames_fading += 1
                building = input_watcher is not None and input_watcher.building
                video = last_item[1]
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
                if loop_start - ui_info_t >= 0.5:
                    if ui_info_t > 0:
                        camera_fps = camera_frames / (loop_start - ui_info_t)
                    camera_frames, ui_info_t = 0, loop_start
                    rates = (camera_fps, _compute_fps(render_times), pose_fps)
                    ui_info = _settings_info(cfg, frame_source, last_item[1], depth_mm, rates, p50_ms, state)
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
                                photo_status=photo_status() if photo_status is not None else "not running",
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
                    halo_garment, preview = list(command[1]), None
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
                drawn = shown if ui.camera_view != "Depth" else None
                if drawn is not None and visible < 1.0:
                    drawn = replace(drawn, tracking_confidence=drawn.tracking_confidence * visible)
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
                        )
                    )
                    log.debug("perf render=%.1f pose=%.1f p50=%.1f p95=%.1f", r_fps, pose_fps, p50_ms, p95_ms)
                    last_title_t = loop_start
            renderer.poll_events()
            for action in renderer.pop_actions():
                if action == "snapshot":
                    if shown is not None and last_item is not None:
                        names = [p.name for p in halo_garment or []]
                        path, _ = save_in_background(
                            last_item[1], depth_mm, shown, active_profile, names, fov_horizontal_deg=fov
                        )
                        log.info("Snapshot saved to %s (stays on this PC)", path)
                        ui.show_toast("Snapshot saved", now_s)
                    else:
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
        renderer.close()
    return render_times


def run_app(
    cfg: dict[str, Any],
    source_override: str | None = None,
    duration_s: float = 0.0,
    halo_wardrobe: HaloWardrobe | None = None,
    halo_rescan: Callable[[], HaloWardrobe] | None = None,
    input_watcher: WardrobeInputWatcher | None = None,
    photo_status: Callable[[], str] | None = None,
) -> int:
    """Start capture + inference threads and run the mirror until the window is closed."""
    frame_source, tracker, worker, calibrator, profile_path = _setup_pipeline(cfg, source_override)
    if input_watcher is not None:
        input_watcher.start()
    frame_source.start()
    worker.start()
    render_times: collections.deque[float] = collections.deque(maxlen=60)
    try:
        render_times = _run_gl_loop(
            cfg,
            frame_source,
            worker,
            calibrator,
            profile_path,
            duration_s,
            halo_wardrobe if halo_wardrobe is not None else HaloWardrobe(),
            halo_rescan,
            input_watcher,
            photo_status,
        )
    finally:
        _, pose_fps, p50_ms, p95_ms = worker.latest()
        log.info(
            "Session summary: render_fps=%.1f pose_fps=%.1f infer_p50=%.1fms infer_p95=%.1fms",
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
    ap.add_argument("--duration", type=float, default=0.0, help="Auto-exit after N seconds (0 = manual)")
    ap.add_argument(
        "--standalone",
        action="store_true",
        help="Run without the phone: no Supabase, only the clothes already on this computer",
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
        "--outfits",
        nargs="?",
        type=Path,
        const=WARDROBE_OUTFITS_DEFAULT,
        default=None,
        help="Hand-made outfit list (default data/wardrobe/outfits.json if present; otherwise automatic: "
        "tops on the jeans, dresses alone). Photo outfits are the default mode anyway",
    )
    args = ap.parse_args(argv)

    cfg = apply_segmentation_override(load_config(args.profile), args.segmentation)
    logging.basicConfig(
        level=getattr(logging, str(cfg["logging"]["level"]).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    switch_ms = apply_runtime_settings(cfg, args.gil_switch_ms)
    log.info("Python thread switch interval: %.2f ms", switch_ms)
    photo_worker: PhotoSyncWorker | None = None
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
    if halo_wardrobe.outfits():
        log.info("Photo outfits: %s", ", ".join(o.name for o in halo_wardrobe.outfits()))
    else:
        log.warning(
            "No photo garments yet: add a piece in the phone app, or put a front and a back photo in "
            "%s/<item_name>/ (e.g. tshirt_002, jeans_002).",
            WARDROBE_INPUTS_DIR,
        )
    photo_sync = (
        None if args.standalone else create_photo_sync(WARDROBE_INPUTS_DIR, WARDROBE_DIR, PHONE_PHOTOS_STATE)
    )
    if photo_sync is not None:
        photo_worker = PhotoSyncWorker(photo_sync)
        photo_worker.start()
    return run_app(
        cfg,
        source_override=args.source,
        duration_s=args.duration,
        halo_wardrobe=halo_wardrobe,
        halo_rescan=halo_rescan,
        input_watcher=input_watcher,
        photo_status=(lambda: photo_worker.status) if photo_worker is not None else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
