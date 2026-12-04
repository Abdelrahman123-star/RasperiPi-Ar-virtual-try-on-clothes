# 06 — Pose and body tracking

## MediaPipe PoseLandmarker (Tasks API)
- Model: `pose_landmarker_lite.task` (fastest). `full`/`heavy` only if the Pi budget allows (measure).
- Running mode: `VIDEO` for benchmarks/tests; `LIVE_STREAM` (async callback) in the app so inference never blocks capture/render.
- Options: `num_poses=1`, `output_segmentation_masks=True`, confidence thresholds from config.
- Outputs: `pose_landmarks` (normalized image coords + visibility), `pose_world_landmarks` (meters, origin at hip center), `segmentation_masks`.
- Input: RGB. Downscale to ~256 px on the long side before inference (config `pose.inference_width`).

## Landmark indices
0 nose · 11/12 L/R shoulder · 13/14 elbow · 15/16 wrist · 23/24 hip · 25/26 knee · 27/28 ankle · 29/30 heel · 31/32 foot index.

## Mirroring
Flip the frame horizontally once before inference (mirror space). Do not flip again later. Document left/right meaning in code comments.

## Smoothing
One Euro filter per coordinate: `min_cutoff` (lower = steadier), `beta` (higher = less lag when moving fast). Tune on recorded sessions. Reference: Casiez et al., 2012 (docs/13).

## Metric body model
- Use world landmarks for shape (bone lengths, widths) and image landmarks for screen position.
- Calibration: user stands facing the camera, arms slightly away from the body, for ~3 s. Take the median of bone lengths: shoulder width, torso length, upper arm, forearm, thigh, shin, hip width. Store in `data/cache/body_profile.json` (local only).
- Depth estimate: `z = focal_px * shoulder_width_m / shoulder_width_px`, with `focal_px = (image_width/2) / tan(fov_h/2)`. Use a smoothed value; treat as approximate.

## Yaw (turning) and facing
- Yaw from the shoulder vector in world coordinates: `yaw = atan2(dz, dx)` of (right_shoulder - left_shoulder), then unwrap and smooth.
- Facing front vs back: use nose/eye landmark visibility. High visibility = front. Add hysteresis so it does not flicker.
- Known weakness: at ~90 degrees the shoulders overlap in the image, so yaw becomes noisy. Mitigate with hip vector, temporal prediction, and clamping rate of change. At ~180 degrees (back to the camera) MediaPipe may swap left/right. Back view is "best effort" — document, do not hide it.

## Loss of tracking
If visibility drops or no pose is found: hold the last pose for ~300 ms, then fade the garment out over ~300 ms. Re-acquire with a quick fade-in. Never snap.

## Testing without a camera
Record sessions (`scripts/record_session.py`) to `data/recordings/` as video + landmark JSON. Unit-test yaw, depth, mirror and smoothing on these files and on synthetic landmarks.
