"""Live check of the Kinect depth: how much of your body has a reading, and how far away you are.

    python scripts/check_depth.py                 # window; stand about 2 m away; Q to quit
    python scripts/check_depth.py --no-window --seconds 10

Left: camera picture with depth colours painted where there is a reading. Nothing is saved.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tryon.camera import FrameSource  # noqa: E402
from tryon.config import load_config  # noqa: E402
from tryon.pose import create_pose_tracker  # noqa: E402

PASS_COVERAGE = 0.90


def body_depth_stats(depth_mm: np.ndarray, mask: np.ndarray) -> tuple[float, float] | None:
    """(share of body pixels with a depth reading, median distance in m); None if no body."""
    body = cv2.resize(mask, (depth_mm.shape[1], depth_mm.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
    if body.sum() < 200:
        return None
    read = body & (depth_mm > 0)
    distance = float(np.median(depth_mm[read])) / 1000.0 if read.any() else 0.0
    return float(read.sum() / body.sum()), distance


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until Q)")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    cfg = load_config(profile="kinect")
    cfg["pose"]["segmentation"] = True
    source = FrameSource("kinect", mirror=True, depth=True)
    tracker = create_pose_tracker(cfg)
    source.start()
    coverage: list[float] = []
    distance: list[float] = []
    frames = depth_frames = farthest = 0
    start = time.perf_counter()
    try:
        while not args.seconds or time.perf_counter() - start < args.seconds:
            item = source.read()
            if item is None:
                time.sleep(0.002)
                continue
            frame = item[1]
            depth = source.latest_depth()
            frames += 1
            text = "No depth from the camera"
            if depth is not None:
                depth_frames += 1
                farthest = max(farthest, int(depth.max()))
                rgb = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)
                result = tracker.process(rgb, int((time.perf_counter() - start) * 1000))
                mask = None if result is None else result.segmentation_mask
                stats = None if mask is None else body_depth_stats(depth, mask)
                text = "No person seen"
                if stats is not None:
                    coverage.append(stats[0])
                    distance.append(stats[1])
                    text = f"body with depth {stats[0]:.0%}   distance {stats[1]:.1f} m"
            if not args.no_window:
                view = frame.copy()
                if depth is not None:
                    full = cv2.resize(depth, (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST)
                    near_far = np.clip((full.astype(np.float32) - 800) / 2700, 0, 1)
                    colours = cv2.applyColorMap((255 - near_far * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                    read = full > 0
                    view[read] = (0.45 * view[read] + 0.55 * colours[read]).astype(np.uint8)
                cv2.putText(view, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(view, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Depth check (Q to quit)", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        source.stop()
        cv2.destroyAllWindows()

    seconds = time.perf_counter() - start
    print(
        f"this tool processed {frames / seconds:.1f} frames/s (it draws and tracks too), "
        f"depth present on {depth_frames}/{frames} frames"
    )
    print(f"farthest depth reading seen: {farthest / 1000.0:.2f} m (the sensor reads about 0.8 to 4 m)")
    if not coverage:
        print("No person was measured. Stand about 2 m from the camera and run it again.")
        return 1
    share = float(np.median(coverage))
    print(
        f"body with depth: median {share:.0%} (pass mark {PASS_COVERAGE:.0%}) | "
        f"distance: median {np.median(distance):.2f} m | measured frames {len(coverage)}"
    )
    return 0 if share >= PASS_COVERAGE else 1


if __name__ == "__main__":
    raise SystemExit(main())
