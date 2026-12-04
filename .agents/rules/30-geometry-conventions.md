# Geometry & coordinate conventions (single source of truth — never mix conventions)
- World/body space: meters, right-handed, +X = body's left-to-right as seen by the camera after mirroring (screen right), +Y = up, +Z = toward the camera.
- MediaPipe image landmarks are normalized [0..1] with Y DOWN; world landmarks are meters with origin at the hip center and Y DOWN. Convert ONCE in `body.py` (flip Y, apply mirror) and never use raw MediaPipe coordinates elsewhere.
- Mirroring: flip the camera frame horizontally ONCE, before pose inference, so everything downstream is already in "mirror space". Document any exception in docs/DECISIONS.md.
- Angles in radians internally; degrees only in config/UI. Yaw = rotation about +Y; 0 = facing the camera; positive = body turned toward screen right.
- Matrices: row-major numpy float32 for CPU math; convert to column-major (`.T.tobytes()`) when uploading to OpenGL. Write a unit test for every conversion.
- Skeleton joints used (MediaPipe indices): nose 0, L/R shoulder 11/12, L/R elbow 13/14, L/R wrist 15/16, L/R hip 23/24, L/R knee 25/26, L/R ankle 27/28, L/R heel 29/30, L/R foot index 31/32. Derived joints: hip_center, shoulder_center, neck, spine.
- Depth from a single camera is ESTIMATED: z = focal_px * real_shoulder_width_m / shoulder_width_px. State this limitation in docs; do not pretend it is exact.
- Every geometry function must have a pytest using synthetic landmarks (no camera needed).
