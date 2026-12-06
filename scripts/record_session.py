"""Explicit opt-in recording of a local test session (video + landmarks under data/recordings/).

Examples:
    python scripts/record_session.py --name turn_test --seconds 15
    python scripts/record_session.py --evaluate data/recordings/turn_test.json

Recordings stay strictly local under data/recordings/ (gitignored) and are never uploaded.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tryon.app import draw_skeleton  # noqa: E402
from tryon.body import create_body_model  # noqa: E402
from tryon.camera import FrameSource  # noqa: E402
from tryon.config import load_config  # noqa: E402
from tryon.pose import PoseResult, create_pose_tracker  # noqa: E402


def _parse_source(value: str | int) -> int | str:
    if isinstance(value, int):
        return value
    return int(value) if value.isdigit() else value


def serialize_pose_frame(
    frame_idx: int, t_s: float, pose: PoseResult | None, action: str | None = None
) -> dict[str, Any]:
    """Serialize one frame's pose result into a JSON-compatible dict."""
    if pose is None:
        entry = {
            "frame_idx": frame_idx,
            "t_s": round(t_s, 4),
            "timestamp_ms": int(t_s * 1000),
            "detected": False,
        }
        if action is not None:
            entry["action"] = action
        return entry
    entry = {
        "frame_idx": frame_idx,
        "t_s": round(t_s, 4),
        "timestamp_ms": pose.timestamp_ms,
        "detected": True,
        "image_landmarks": np.round(pose.image_landmarks, 5).tolist(),
        "world_landmarks": np.round(pose.world_landmarks, 5).tolist(),
        "visibility": np.round(pose.visibility, 4).tolist(),
    }
    if action is not None:
        entry["action"] = action
    return entry


def parse_action_plan(value: str | None) -> list[tuple[str, float]]:
    """Parse `label:seconds,label:seconds` into ordered recording segments."""
    if not value:
        return []
    plan: list[tuple[str, float]] = []
    for item in value.split(","):
        label, _, seconds = item.strip().partition(":")
        if not label or not seconds:
            raise ValueError(f"Invalid action segment {item!r}; expected label:seconds")
        duration = float(seconds)
        if duration <= 0.0:
            raise ValueError(f"Action duration must be positive: {item!r}")
        plan.append((label, duration))
    return plan


def action_at_time(t_s: float, plan: list[tuple[str, float]]) -> str | None:
    """Return the action label active at time `t_s`, or None outside the plan."""
    elapsed = 0.0
    for label, duration in plan:
        elapsed += duration
        if t_s < elapsed:
            return label
    return None


def deserialize_pose_result(entry: dict[str, Any]) -> PoseResult | None:
    """Reconstruct a PoseResult from a serialized session frame dict."""
    if not entry.get("detected"):
        return None
    return PoseResult(
        timestamp_ms=int(entry["timestamp_ms"]),
        image_landmarks=np.asarray(entry["image_landmarks"], dtype=np.float32),
        world_landmarks=np.asarray(entry["world_landmarks"], dtype=np.float32),
        visibility=np.asarray(entry["visibility"], dtype=np.float32),
        segmentation_mask=None,
    )


def evaluate_session_data(
    session: dict[str, Any],
    cfg: dict[str, Any],
    flip_threshold_deg: float = 35.0,
) -> dict[str, Any]:
    """Replay recorded landmarks through BodyModel and measure yaw range and flip rate."""
    width = int(session["width"])
    height = int(session["height"])
    body = create_body_model(cfg)
    yaws_deg: list[float] = []
    segment_yaws: dict[str, list[float]] = {}
    detected = 0

    for entry in session.get("frames", []):
        pose = deserialize_pose_result(entry)
        if pose is not None:
            detected += 1
        state = body.update(pose, width, height, float(entry["t_s"]))
        if state is not None and pose is not None:
            yaw_deg = math.degrees(state.yaw)
            yaws_deg.append(yaw_deg)
            action = entry.get("action")
            if action:
                segment_yaws.setdefault(str(action), []).append(yaw_deg)

    if len(yaws_deg) < 2:
        return {
            "total_frames": len(session.get("frames", [])),
            "detected_frames": detected,
            "min_yaw_deg": 0.0,
            "max_yaw_deg": 0.0,
            "yaw_span_deg": 0.0,
            "flip_count": 0,
            "stable_pct": 0.0,
            "passed_90_pct": False,
        }

    deltas = [abs(yaws_deg[i] - yaws_deg[i - 1]) for i in range(1, len(yaws_deg))]
    flips = sum(1 for d in deltas if d > flip_threshold_deg)
    stable_pct = 100.0 * (1.0 - flips / len(deltas))
    segments = {
        label: {
            "frames": len(values),
            "min_yaw_deg": min(values),
            "max_yaw_deg": max(values),
            "yaw_span_deg": max(values) - min(values),
        }
        for label, values in segment_yaws.items()
        if values
    }
    return {
        "total_frames": len(session.get("frames", [])),
        "detected_frames": detected,
        "min_yaw_deg": min(yaws_deg),
        "max_yaw_deg": max(yaws_deg),
        "yaw_span_deg": max(yaws_deg) - min(yaws_deg),
        "flip_count": flips,
        "stable_pct": stable_pct,
        "passed_90_pct": stable_pct >= 90.0,
        "segments": segments,
    }


def record_session(
    cfg: dict[str, Any],
    out_dir: Path,
    name: str,
    seconds: float,
    source_override: str | None = None,
    no_preview: bool = False,
    actions: list[tuple[str, float]] | None = None,
) -> tuple[Path, Path]:
    """Capture mirrored video + landmarks for `seconds` and write .mp4 + .json locally."""
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"{name}.mp4"
    json_path = out_dir / f"{name}.json"

    cam = cfg["camera"]
    source = _parse_source(source_override if source_override is not None else cam["source"])
    src = FrameSource(
        source=source,
        width=int(cam["width"]),
        height=int(cam["height"]),
        fps=int(cam["fps"]),
        mirror=bool(cam["mirror"]),
    )
    tracker = create_pose_tracker(cfg)
    body = create_body_model(cfg)
    writer: cv2.VideoWriter | None = None
    frames_log: list[dict[str, Any]] = []
    actual_w, actual_h = int(cam["width"]), int(cam["height"])

    src.start()
    t0 = time.perf_counter()
    try:
        while True:
            now_s = time.perf_counter() - t0
            if now_s >= seconds:
                break
            item = src.read()
            if item is None:
                time.sleep(0.002)
                continue
            _, frame_bgr = item
            if writer is None:
                actual_h, actual_w = frame_bgr.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(video_path), fourcc, float(cam["fps"]), (actual_w, actual_h))
            writer.write(frame_bgr)

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pose = tracker.process(frame_rgb, int(now_s * 1000.0))
            state = body.update(pose, actual_w, actual_h, now_s)
            frames_log.append(
                serialize_pose_frame(len(frames_log), now_s, pose, action_at_time(now_s, actions or []))
            )

            if not no_preview:
                preview = frame_bgr.copy()
                if state is not None:
                    draw_skeleton(preview, state)
                yaw_txt = f"{math.degrees(state.yaw):+5.1f} deg" if state else "n/a"
                cv2.putText(
                    preview,
                    f"REC {now_s:4.1f}/{seconds:.1f}s | Yaw: {yaw_txt} | [Q] stop",
                    (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow("Record Session (local only)", preview)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        src.stop()
        tracker.close()
        if writer is not None:
            writer.release()
        if not no_preview:
            cv2.destroyAllWindows()

    payload = {
        "version": 1,
        "source": str(source),
        "width": actual_w,
        "height": actual_h,
        "mirror": bool(cam["mirror"]),
        "fov_horizontal_deg": float(cam["fov_horizontal_deg"]),
        "frames": frames_log,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return video_path, json_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Record local test session (video + landmarks) or evaluate one")
    ap.add_argument("--profile", default="laptop", help="Config profile name")
    ap.add_argument("--source", default=None, help="Override camera.source (webcam index, URL, or video)")
    ap.add_argument("--name", default="session", help="Output base filename under data/recordings/")
    ap.add_argument("--seconds", type=float, default=15.0, help="Recording duration in seconds")
    ap.add_argument("--no-preview", action="store_true", help="Disable OpenCV preview window")
    ap.add_argument(
        "--actions",
        default=None,
        help="Optional labelled segments, e.g. standing:5,arms:5,walking:5,turn-left:5",
    )
    ap.add_argument("--evaluate", type=Path, default=None, help="Evaluate an existing session JSON file")
    args = ap.parse_args(argv)

    cfg = load_config(args.profile)
    if args.evaluate is not None:
        session = json.loads(args.evaluate.read_text(encoding="utf-8"))
        metrics = evaluate_session_data(session, cfg)
        print(f"Session         : {args.evaluate}")
        print(f"Frames          : {metrics['total_frames']} (detected {metrics['detected_frames']})")
        print(
            f"Yaw range (deg) : {metrics['min_yaw_deg']:+.1f} to {metrics['max_yaw_deg']:+.1f} "
            f"(span {metrics['yaw_span_deg']:.1f})"
        )
        print(f"Flips (>35 deg) : {metrics['flip_count']} | Stable: {metrics['stable_pct']:.1f}%")
        print(f"DoD (>=90%)     : {'PASS' if metrics['passed_90_pct'] else 'FAIL'}")
        return 0 if metrics["passed_90_pct"] else 1

    out_dir = ROOT / "data" / "recordings"
    try:
        actions = parse_action_plan(args.actions)
    except ValueError as exc:
        ap.error(str(exc))
    video_path, json_path = record_session(
        cfg,
        out_dir,
        args.name,
        args.seconds,
        source_override=args.source,
        no_preview=args.no_preview,
        actions=actions,
    )
    print(f"Saved local recording:\n  video: {video_path}\n  landmarks: {json_path}")
    session = json.loads(json_path.read_text(encoding="utf-8"))
    metrics = evaluate_session_data(session, cfg)
    print(
        f"Summary: {metrics['total_frames']} frames ({metrics['detected_frames']} detected), "
        f"yaw {metrics['min_yaw_deg']:+.1f}..{metrics['max_yaw_deg']:+.1f} deg, "
        f"stable {metrics['stable_pct']:.1f}% (flips={metrics['flip_count']})"
    )
    if metrics.get("segments"):
        for label, segment in metrics["segments"].items():
            print(
                f"  {label}: {segment['frames']} frames, "
                f"yaw {segment['min_yaw_deg']:+.1f}..{segment['max_yaw_deg']:+.1f} deg"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
