"""PoseTracker (Phase 1): MediaPipe PoseLandmarker (Tasks API) behind a small interface.

Contract (see docs/01 and docs/06):
    process(frame_rgb, timestamp_ms) -> PoseResult | None
PoseResult holds image landmarks (normalized), world landmarks (meters), visibility and an optional
segmentation mask. No other module may import mediapipe directly.
"""
