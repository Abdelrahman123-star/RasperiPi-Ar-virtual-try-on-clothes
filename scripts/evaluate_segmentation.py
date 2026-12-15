"""Evaluate body segmentation on a real source (webcam/video) using the app's real pipeline classes.

For each mode (off | geometry | thread | inline) it builds PoseTracker -> BodyModel -> InferenceWorker
(+ SegmentationPipeline), feeds frames exactly like the app, and measures:
  - segmenter init time and process memory (RSS) before/after setup and peak
  - pose inference p50/p95, pose update rate and the longest gap between pose updates (stalls)
  - segmenter inference p50/p95, frames dropped by the latest-frame-wins slot, labelling p50/p95
  - label quality: valid maps, UNKNOWN share of person pixels, mean confidence, frame-to-frame label
    flicker, and IoU between the multiclass "person" pixels and the pose person mask of the same frame
Debug grids (webcam | BEFORE person mask | AFTER classes | AFTER parts) are saved to --out, which must
stay local (data/recordings/ is gitignored: it contains your face).

Example:
  python scripts/evaluate_segmentation.py --modes off,thread,inline,geometry --seconds 20 --show
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ACTIONS = ("stand still", "raise both arms", "bend elbows", "cross arms", "hands on chest", "turn left/right")


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[int(q * (len(ordered) - 1))]


def _run_mode(mode: str, args: argparse.Namespace, frame_source: Any, out_dir: Path) -> dict[str, Any]:
    import cv2
    import numpy as np

    from tryon.app import InferenceWorker, apply_segmentation_override
    from tryon.body import BodyProfile, create_body_model
    from tryon.config import load_config
    from tryon.platform import process_rss_bytes
    from tryon.pose import create_pose_tracker
    from tryon.segmentation import BodyPart, SegClass, compose_debug_panels, create_segmentation_pipeline

    cfg = apply_segmentation_override(load_config(args.profile), mode)
    rss_before = process_rss_bytes() or 0
    t0 = time.perf_counter()
    tracker = create_pose_tracker(cfg)
    pipeline = create_segmentation_pipeline(cfg)
    setup_ms = (time.perf_counter() - t0) * 1000.0
    seg_init_ms = getattr(getattr(pipeline, "_segmenter", None), "init_ms", None)
    profile = BodyProfile.load(ROOT / cfg["calibration"]["profile_path"])
    worker = InferenceWorker(
        tracker,
        create_body_model(cfg, profile=profile),
        inference_width=int(cfg["pose"]["inference_width"]),
        max_prediction_s=0.0,
        segmentation=pipeline,
    )
    worker.start()
    rss_after = process_rss_bytes() or 0
    rss_peak = rss_after

    update_times: list[float] = []
    last_state_id = None
    last_parts_ts: int | None = None
    prev_labels = None
    valid = unknown_share = mean_conf = flicker = None
    valid_list: list[float] = []
    unknown_list: list[float] = []
    conf_list: list[float] = []
    flicker_list: list[float] = []
    iou_list: list[float] = []
    weight_list: list[float] = []
    age_list: list[float] = []
    pose_masks: dict[int, Any] = {}
    seen_class_ts: set[int] = set()
    per_action: dict[str, list[float]] = {a: [] for a in ACTIONS}
    saved = 0
    next_save = args.warmup
    t_start = time.perf_counter()
    win = f"segmentation debug [{mode}]"
    shown = False
    last_frame = None
    try:
        while True:
            now = time.perf_counter()
            elapsed = now - t_start
            if elapsed >= args.warmup + args.seconds:
                break
            measuring = elapsed >= args.warmup
            action = ACTIONS[
                min(int((elapsed - args.warmup) / max(args.seconds, 1e-3) * len(ACTIONS)), len(ACTIONS) - 1)
            ]
            item = frame_source.read()
            if item is not None:
                last_frame = item[1]
                worker.submit(item[0], item[1], elapsed)
            state, _, _, _ = worker.latest()
            if state is not None and id(state) != last_state_id:
                last_state_id = id(state)
                if measuring:
                    update_times.append(now)
            snap = pipeline.snapshot() if pipeline is not None else None
            if snap is not None and snap.parts is not None and snap.parts.timestamp_ms != last_parts_ts:
                parts = snap.parts
                last_parts_ts = parts.timestamp_ms
                if snap.person_mask is not None:
                    pose_masks[parts.timestamp_ms] = snap.person_mask
                    while len(pose_masks) > 60:
                        pose_masks.pop(next(iter(pose_masks)))
                if measuring:
                    person = parts.labels != BodyPart.NONE
                    n_person = int(np.count_nonzero(person))
                    valid = 1.0 if parts.valid else 0.0
                    valid_list.append(valid)
                    if n_person and parts.valid:
                        unknown_share = float(np.count_nonzero(parts.labels == BodyPart.UNKNOWN)) / n_person
                        labelled = person & (parts.labels != BodyPart.UNKNOWN)
                        mean_conf = float(parts.confidence[labelled].mean()) if np.any(labelled) else 0.0
                        unknown_list.append(unknown_share)
                        conf_list.append(mean_conf)
                        per_action[action].append(mean_conf)
                        if prev_labels is not None and prev_labels.shape == parts.labels.shape:
                            both = person & (prev_labels != BodyPart.NONE)
                            if np.any(both):
                                flicker = float(
                                    np.count_nonzero(prev_labels[both] != parts.labels[both])
                                ) / int(np.count_nonzero(both))
                                flicker_list.append(flicker)
                        prev_labels = parts.labels
                    if parts.class_age_ms is not None:
                        age_list.append(parts.class_age_ms)
                        weight_list.append(parts.class_weight)
                if snap.classes is not None and snap.classes.timestamp_ms not in seen_class_ts:
                    seen_class_ts.add(snap.classes.timestamp_ms)
                    pm = pose_masks.get(snap.classes.timestamp_ms)
                    if measuring and pm is not None and pm.shape == snap.classes.class_mask.shape:
                        a = snap.classes.class_mask != SegClass.BACKGROUND
                        b = pm >= 128
                        union = np.count_nonzero(a | b)
                        if union:
                            iou_list.append(float(np.count_nonzero(a & b)) / union)
            if snap is not None and (
                args.show or (measuring and elapsed >= next_save and saved < args.max_saves)
            ):
                grid = compose_debug_panels(snap)
                if grid is not None:
                    cv2.putText(
                        grid,
                        f"{mode} | do: {action}",
                        (6, grid.shape[0] // 2 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    if measuring and elapsed >= next_save and saved < args.max_saves:
                        cv2.imwrite(str(out_dir / f"{mode}_{saved:02d}.png"), grid)
                        saved += 1
                        next_save = elapsed + args.save_every
                    if args.show:
                        cv2.imshow(win, grid)
                        shown = True
            elif args.show and pipeline is None and last_frame is not None and item is not None:
                view = cv2.resize(last_frame, (1024, 576))
                cv2.putText(
                    view,
                    f"{mode} | do: {action}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(win, view)
                shown = True
            if args.show and (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
            rss_peak = max(rss_peak, process_rss_bytes() or 0)
            time.sleep(0.004)
        _, pose_fps, pose_p50, pose_p95 = worker.latest()
        seg_stats = pipeline.stats() if pipeline is not None else {}
    finally:
        worker.stop()
        tracker.close()
        if shown:
            cv2.destroyWindow(win)

    gaps = [b - a for a, b in zip(update_times, update_times[1:], strict=False)]
    duration = (update_times[-1] - update_times[0]) if len(update_times) > 1 else float("nan")
    return {
        "mode": mode,
        "setup_ms": round(setup_ms, 1),
        "seg_init_ms": None if seg_init_ms is None else round(seg_init_ms, 1),
        "rss_before_mb": round(rss_before / 1e6, 1),
        "rss_after_setup_mb": round(rss_after / 1e6, 1),
        "rss_peak_mb": round(rss_peak / 1e6, 1),
        "pose_updates_per_s": round((len(update_times) - 1) / duration, 1) if len(update_times) > 1 else 0.0,
        "pose_gap_p95_ms": round(_pct(gaps, 0.95) * 1000.0, 1) if gaps else None,
        "pose_gap_max_ms": round(max(gaps) * 1000.0, 1) if gaps else None,
        "pose_gap_max_at_s": round(update_times[gaps.index(max(gaps))] - t_start, 1) if gaps else None,
        "pose_infer_p50_ms": round(pose_p50, 1),
        "pose_infer_p95_ms": round(pose_p95, 1),
        "seg_p50_ms": round(seg_stats.get("seg_p50_ms", float("nan")), 1) if seg_stats else None,
        "seg_p95_ms": round(seg_stats.get("seg_p95_ms", float("nan")), 1) if seg_stats else None,
        "seg_processed": int(seg_stats.get("seg_processed", 0)) if seg_stats else None,
        "seg_dropped": int(seg_stats.get("seg_dropped", 0)) if seg_stats else None,
        "label_p50_ms": round(seg_stats.get("label_p50_ms", float("nan")), 2) if seg_stats else None,
        "label_p95_ms": round(seg_stats.get("label_p95_ms", float("nan")), 2) if seg_stats else None,
        "part_maps": len(valid_list),
        "valid_share": round(statistics.fmean(valid_list), 3) if valid_list else None,
        "unknown_share_mean": round(statistics.fmean(unknown_list), 3) if unknown_list else None,
        "confidence_mean": round(statistics.fmean(conf_list), 3) if conf_list else None,
        "flicker_mean": round(statistics.fmean(flicker_list), 4) if flicker_list else None,
        "flicker_p95": round(_pct(flicker_list, 0.95), 4) if flicker_list else None,
        "class_vs_pose_person_iou_mean": round(statistics.fmean(iou_list), 3) if iou_list else None,
        "class_age_p50_ms": round(_pct(age_list, 0.5), 1) if age_list else None,
        "class_weight_mean": round(statistics.fmean(weight_list), 3) if weight_list else None,
        "confidence_by_action": {
            k: round(statistics.fmean(v), 3) if v else None for k, v in per_action.items()
        },
        "saved_images": saved,
    }


def main() -> int:
    from tryon.app import _parse_source
    from tryon.camera import FrameSource
    from tryon.config import load_config
    from tryon.platform import machine_name

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="laptop")
    ap.add_argument("--source", default=None, help="webcam index, URL or video file (default: config)")
    ap.add_argument("--modes", default="off,geometry,thread,inline")
    ap.add_argument("--seconds", type=float, default=20.0, help="measured seconds per mode")
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--save-every", type=float, default=3.0)
    ap.add_argument("--max-saves", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "data" / "recordings" / "seg_stage1"))
    ap.add_argument("--show", action="store_true", help="live 2x2 debug window (q to skip a mode)")
    args = ap.parse_args()

    cfg = load_config(args.profile)
    cam = cfg["camera"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = _parse_source(args.source if args.source is not None else cam["source"])
    frame_source = FrameSource(
        source, int(cam["width"]), int(cam["height"]), int(cam["fps"]), bool(cam["mirror"])
    )
    frame_source.start()
    results = []
    try:
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            print(f"--- mode {mode}: please do, in order: {', '.join(ACTIONS)}", flush=True)
            results.append(_run_mode(mode, args, frame_source, out_dir))
            print(json.dumps(results[-1], indent=2), flush=True)
    finally:
        frame_source.stop()
    report = {"machine": machine_name(), "source": str(source), "profile": args.profile, "results": results}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out_dir / f"report_{stamp}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report and debug images to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
