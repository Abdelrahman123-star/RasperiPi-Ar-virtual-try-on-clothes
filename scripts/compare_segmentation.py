"""Frame-identical comparison of segmentation variants on a recorded video (repeatable, offline).

Variants, all computed on the SAME frames and the SAME pose result:
  geometry : body parts from pose person mask + bone geometry only (no class model)
  full     : class model on the downscaled full frame (inference resolution), used as a fresh hint
  roi      : class model on a person crop from the full-resolution frame, used as a fresh hint
The class model runs synchronously here (age 0) to measure its quality, not its latency in the live loop.

Class-quality proxies (no hand-labelled ground truth exists, so these are indirect but objective):
  hand_skin   share of visible hand centres (mean of index+pinky landmarks) classed body-skin
  face_skin   share of visible nose pixels classed face-skin
  false_pos   share of class "person" pixels more than 3 px outside the pose person mask
  person_iou  IoU of class "person" vs pose person mask (inside the region the class model saw)
Part-map metrics: UNKNOWN share of person pixels, mean confidence, frame-to-frame label flicker.
Results are split into front-facing (|yaw| < 30 deg) and turned frames.

Example:
  python scripts/compare_segmentation.py --video data/recordings/stage0_webcam_motion_20261206.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

VARIANTS = ("geometry", "full", "roi")


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[int(q * (len(ordered) - 1))], 2)


def main() -> int:
    import cv2
    import numpy as np

    from tryon.body import (
        LEFT_INDEX,
        LEFT_PINKY,
        LEFT_SHOULDER,
        NOSE,
        RIGHT_INDEX,
        RIGHT_PINKY,
        RIGHT_SHOULDER,
    )
    from tryon.config import load_config
    from tryon.platform import machine_name
    from tryon.pose import compute_inference_size, create_pose_tracker
    from tryon.segmentation import (
        CLASS_NO_DATA,
        BodyPart,
        BodyPartLabeler,
        MediaPipeMulticlassSegmenter,
        SegClass,
        SegmentationConfig,
        SegmentationPipeline,
        colorize_classes,
        colorize_parts,
        landmarks_to_pixels,
        map_roi_result,
    )

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--video", default=str(ROOT / "data" / "recordings" / "stage0_webcam_motion_20261206.mp4")
    )
    ap.add_argument("--profile", default="laptop")
    ap.add_argument("--stride", type=int, default=2, help="use every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole video")
    ap.add_argument("--save-every", type=int, default=40, help="save a comparison image every N used frames")
    ap.add_argument("--save-turned", type=int, default=0, help="also save the first N turned frames")
    ap.add_argument("--out", default=str(ROOT / "data" / "recordings" / "seg_stage1_compare"))
    args = ap.parse_args()

    cfg = load_config(args.profile)
    seg_cfg = SegmentationConfig.from_dict({**cfg["segmentation"], "enabled": True})
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Cannot open {args.video}")
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = create_pose_tracker(cfg)
    segmenter = MediaPipeMulticlassSegmenter(seg_cfg.model)
    roi_helper = SegmentationPipeline(seg_cfg, None)  # only for class_input(); never runs a model
    labelers = {v: BodyPartLabeler(seg_cfg) for v in VARIANTS}
    infer_w = int(cfg["pose"]["inference_width"])

    stats: dict[str, dict[str, list[float]]] = {
        f"{v}/{g}": {
            k: []
            for k in (
                "hand_skin",
                "face_skin",
                "false_pos",
                "person_iou",
                "unknown",
                "conf",
                "flicker",
                "seg_ms",
                "label_ms",
            )
        }
        for v in VARIANTS
        for g in ("front", "turned")
    }
    prev_labels: dict[str, Any] = {v: None for v in VARIANTS}
    crop_ms: list[float] = []
    frame_idx = used = saved = turned_saved = 0
    no_pose = 0
    t_start = time.perf_counter()
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_idx += 1
            if (frame_idx - 1) % args.stride:
                continue
            if args.max_frames and used >= args.max_frames:
                break
            h0, w0 = frame_bgr.shape[:2]
            tw, th = compute_inference_size(w0, h0, infer_w)
            small_rgb = cv2.cvtColor(
                cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            )
            ts = int(frame_idx * 1000.0 / fps)
            pose = tracker.process(small_rgb, ts)
            if pose is None or pose.segmentation_mask is None:
                no_pose += 1
                for v in VARIANTS:
                    prev_labels[v] = None
                continue
            used += 1
            mask = pose.segmentation_mask
            mh, mw = mask.shape
            lm_px = landmarks_to_pixels(pose.image_landmarks, mw, mh)
            wl = pose.world_landmarks
            yaw = math.degrees(
                math.atan2(
                    float(wl[LEFT_SHOULDER, 2] - wl[RIGHT_SHOULDER, 2]),
                    float(wl[LEFT_SHOULDER, 0] - wl[RIGHT_SHOULDER, 0]),
                )
            )
            group = "front" if abs(yaw) < 30.0 else "turned"
            pose_person = mask >= 128
            pose_grown = cv2.dilate(pose_person.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

            classes: dict[str, Any] = {"geometry": None}
            res_full = segmenter.process(small_rgb, ts)
            classes["full"] = res_full
            t0 = time.perf_counter()
            crop, mapping = roi_helper.class_input(small_rgb, pose, frame_bgr)
            crop_ms.append((time.perf_counter() - t0) * 1000.0)
            res_roi = segmenter.process(crop, ts)
            if res_roi is not None and mapping is not None:
                res_roi = map_roi_result(res_roi, mapping)
            classes["roi"] = res_roi

            outputs = {}
            for v in VARIANTS:
                s = stats[f"{v}/{group}"]
                res = classes[v]
                cm = None if res is None else res.class_mask
                if res is not None:
                    s["seg_ms"].append(res.infer_ms)
                    seen = cm != CLASS_NO_DATA
                    cls_person = seen & (cm != SegClass.BACKGROUND)
                    n_cls = int(np.count_nonzero(cls_person))
                    if n_cls:
                        s["false_pos"].append(float(np.count_nonzero(cls_person & ~pose_grown)) / n_cls)
                    union = np.count_nonzero((cls_person | pose_person) & seen)
                    if union:
                        s["person_iou"].append(float(np.count_nonzero(cls_person & pose_person)) / union)
                    for idx_a, idx_b in ((LEFT_INDEX, LEFT_PINKY), (RIGHT_INDEX, RIGHT_PINKY)):
                        if min(pose.visibility[idx_a], pose.visibility[idx_b]) >= 0.6:
                            x, y = np.round(0.5 * (lm_px[idx_a] + lm_px[idx_b])).astype(int)
                            if 0 <= x < mw and 0 <= y < mh and cm[y, x] != CLASS_NO_DATA:
                                s["hand_skin"].append(1.0 if cm[y, x] == SegClass.BODY_SKIN else 0.0)
                    if pose.visibility[NOSE] >= 0.6:
                        x, y = np.round(lm_px[NOSE]).astype(int)
                        if 0 <= x < mw and 0 <= y < mh and cm[y, x] != CLASS_NO_DATA:
                            s["face_skin"].append(1.0 if cm[y, x] == SegClass.FACE_SKIN else 0.0)
                parts = labelers[v].label(
                    mask,
                    lm_px,
                    pose.visibility,
                    wl[:, 2],
                    class_mask=cm,
                    class_weight=0.0 if cm is None else 1.0,
                    timestamp_ms=ts,
                )
                outputs[v] = parts
                s["label_ms"].append(parts.label_ms)
                person = parts.labels != BodyPart.NONE
                n_person = int(np.count_nonzero(person))
                if n_person and parts.valid:
                    s["unknown"].append(float(np.count_nonzero(parts.labels == BodyPart.UNKNOWN)) / n_person)
                    labelled = person & (parts.labels != BodyPart.UNKNOWN)
                    if np.any(labelled):
                        s["conf"].append(float(parts.confidence[labelled].mean()))
                    prev = prev_labels[v]
                    if prev is not None:
                        both = person & (prev != BodyPart.NONE)
                        if np.any(both):
                            s["flicker"].append(
                                float(np.count_nonzero(prev[both] != parts.labels[both]))
                                / np.count_nonzero(both)
                            )
                prev_labels[v] = parts.labels

            save_turned = group == "turned" and turned_saved < args.save_turned and used % 3 == 0
            turned_saved += int(save_turned)
            if used % args.save_every == 1 or save_turned:
                scale = 3
                size = (mw * scale, mh * scale)

                def up(img: np.ndarray, size: tuple[int, int] = size) -> np.ndarray:
                    return cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)

                base = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR)
                tiles = [cv2.resize(base, size, interpolation=cv2.INTER_LINEAR)]
                for v in ("full", "roi"):
                    res = classes[v]
                    tile = cv2.addWeighted(tiles[0], 0.35, up(colorize_classes(res.class_mask)), 0.65, 0)
                    tiles.append(tile)
                for v in ("geometry", "roi"):
                    p = outputs[v]
                    tiles.append(
                        up(
                            np.where(
                                (p.labels != 0)[..., None],
                                colorize_parts(p.labels, p.confidence),
                                (base * 0.35).astype(np.uint8),
                            )
                        )
                    )
                titles = [
                    "webcam",
                    "classes: full frame",
                    "classes: person crop",
                    "parts: geometry",
                    "parts: crop hint",
                ]
                for tile, title in zip(tiles, titles, strict=True):
                    cv2.putText(
                        tile, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA
                    )
                    cv2.putText(
                        tile, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
                    )
                blank = np.zeros_like(tiles[0])
                cv2.putText(
                    blank,
                    f"frame {frame_idx} yaw {yaw:+.0f} deg ({group})",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                grid = np.vstack([np.hstack(tiles[:3]), np.hstack([blank, tiles[3], tiles[4]])])
                cv2.imwrite(str(out_dir / f"compare_{frame_idx:04d}.png"), grid)
                saved += 1
    finally:
        cap.release()
        tracker.close()
        segmenter.close()

    summary: dict[str, Any] = {}
    for key, s in stats.items():
        summary[key] = {
            "n": len(s["label_ms"]),
            "hand_skin": _mean(s["hand_skin"]),
            "hand_samples": len(s["hand_skin"]),
            "face_skin": _mean(s["face_skin"]),
            "false_pos": _mean(s["false_pos"]),
            "person_iou": _mean(s["person_iou"]),
            "unknown": _mean(s["unknown"]),
            "conf": _mean(s["conf"]),
            "flicker_mean": _mean(s["flicker"]),
            "flicker_p95": _pct(s["flicker"], 0.95),
            "seg_p50_ms": _pct(s["seg_ms"], 0.5),
            "seg_p95_ms": _pct(s["seg_ms"], 0.95),
            "label_p50_ms": _pct(s["label_ms"], 0.5),
            "label_p95_ms": _pct(s["label_ms"], 0.95),
        }
    report = {
        "machine": machine_name(),
        "video": args.video,
        "frames_read": frame_idx,
        "frames_used": used,
        "frames_without_pose": no_pose,
        "stride": args.stride,
        "crop_prep_p50_ms": _pct(crop_ms, 0.5),
        "crop_prep_p95_ms": _pct(crop_ms, 0.95),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "variants": summary,
        "saved_images": saved,
    }
    print(json.dumps(report, indent=2))
    (out_dir / f"compare_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(
        json.dumps(report, indent=2), "utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
