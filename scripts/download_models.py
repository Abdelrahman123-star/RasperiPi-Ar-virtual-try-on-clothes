"""Download MediaPipe pose models into models/ (needs internet; Windows and Pi)."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_URLS: dict[str, str] = {
    "lite": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "full": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
}


def download_model(variant: str) -> Path:
    url = MODEL_URLS[variant]
    dest = MODELS_DIR / f"pose_landmarker_{variant}.task"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"Already presXbox One Kinect v2ent: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"Downloading {url}\n -> {dest}")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed trusted URL
    print(f"Done ({dest.stat().st_size / 1e6:.1f} MB). If the URL has changed, see docs/13_REFERENCES.md.")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MediaPipe Pose Landmarker .task model(s).")
    parser.add_argument(
        "--model",
        choices=("lite", "full", "both"),
        default="lite",
        help="Model variant to download (lite for Pi 5, full for laptop, or both).",
    )
    args = parser.parse_args()
    variants = ("lite", "full") if args.model == "both" else (args.model,)
    for variant in variants:
        download_model(variant)


if __name__ == "__main__":
    main()
