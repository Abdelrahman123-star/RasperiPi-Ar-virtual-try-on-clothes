"""Download the MediaPipe pose model into models/ (needs internet; Windows and Pi)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
DEST = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_lite.task"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Already present: {DEST}")
        return
    print(f"Downloading {URL}\n -> {DEST}")
    urllib.request.urlretrieve(URL, DEST)  # noqa: S310 - fixed trusted URL
    print(f"Done ({DEST.stat().st_size / 1e6:.1f} MB). If the URL has changed, see docs/13_REFERENCES.md.")


if __name__ == "__main__":
    main()
