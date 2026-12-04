"""Benchmark MediaPipe pose speed on any source (webcam index, URL, or video file).

Example: python scripts/benchmark_pose.py --source assets/test_videos/walk.mp4 --seconds 20
Reports pose FPS and p50/p95 inference time. Paste results into docs/PROGRESS.md (with machine name).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def main() -> int:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    from tryon.camera import FrameSource
    from tryon.platform import machine_name

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam index, URL, or video file")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--warmup", type=float, default=3.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--infer-width", type=int, default=256)
    ap.add_argument("--model", default=str(ROOT / "models" / "pose_landmarker_lite.task"))
    ap.add_argument("--no-mask", action="store_true", help="disable segmentation mask output")
    args = ap.parse_args()

    if not Path(args.model).exists():
        print("Model missing. Run: python scripts/download_models.py")
        return 1

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        output_segmentation_masks=not args.no_mask,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    src = FrameSource(parse_source(args.source), args.width, args.height, mirror=True)
    src.start()

    times_ms: list[float] = []
    detected = 0
    frames = 0
    t_start = time.perf_counter()
    ts_ms = 0
    try:
        while time.perf_counter() - t_start < args.warmup + args.seconds:
            item = src.read()
            if item is None:
                time.sleep(0.001)
                continue
            _, frame = item
            h, w = frame.shape[:2]
            scale = args.infer_width / max(h, w)
            small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms += 33
            t0 = time.perf_counter()
            result = landmarker.detect_for_video(image, ts_ms)
            dt = (time.perf_counter() - t0) * 1000.0
            if time.perf_counter() - t_start >= args.warmup:
                times_ms.append(dt)
                frames += 1
                detected += 1 if result.pose_landmarks else 0
    finally:
        src.stop()
        landmarker.close()

    if not times_ms:
        print("No frames processed. Check the source.")
        return 1
    times_sorted = sorted(times_ms)
    p95 = times_sorted[int(0.95 * (len(times_sorted) - 1))]
    mean_ms = statistics.fmean(times_ms)
    print(f"Machine         : {machine_name()}")
    print(
        f"Source          : {args.source}  capture {args.width}x{args.height}, infer width {args.infer_width}"
    )
    print(f"Frames measured : {frames}  (pose detected in {detected})")
    print(f"Inference ms    : mean {mean_ms:.1f} | p50 {statistics.median(times_ms):.1f} | p95 {p95:.1f}")
    print(f"Max pose FPS    : {1000.0 / mean_ms:.1f}  (inference only; end-to-end is lower)")
    print("Copy these numbers into docs/PROGRESS.md (Benchmarks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
