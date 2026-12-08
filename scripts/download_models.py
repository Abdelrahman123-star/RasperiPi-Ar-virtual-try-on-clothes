"""Download MediaPipe models into models/ (needs internet; Windows and Pi)."""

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
    # Apache-2.0 (model card: huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass)
    "segmenter": (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
    ),
}
MODEL_FILES: dict[str, str] = {
    "lite": "pose_landmarker_lite.task",
    "full": "pose_landmarker_full.task",
    "segmenter": "selfie_multiclass_256x256.tflite",
}


def download_model(variant: str) -> Path:
    url = MODEL_URLS[variant]
    dest = MODELS_DIR / MODEL_FILES[variant]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"Already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    print(f"Downloading {url}\n -> {dest}")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed trusted URL
    print(f"Done ({dest.stat().st_size / 1e6:.1f} MB). If the URL has changed, see docs/13_REFERENCES.md.")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MediaPipe model files.")
    parser.add_argument(
        "--model",
        choices=("lite", "full", "both", "segmenter"),
        default="lite",
        help="lite (Pi 5), full (laptop), both pose models, or segmenter (multiclass body segmentation).",
    )
    args = parser.parse_args()
    variants = ("lite", "full") if args.model == "both" else (args.model,)
    for variant in variants:
        download_model(variant)


if __name__ == "__main__":
    main()
