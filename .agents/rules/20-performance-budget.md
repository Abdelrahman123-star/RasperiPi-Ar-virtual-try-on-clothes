# Performance budget (Raspberry Pi 5, CPU only) — treat as REQUIREMENTS
Targets (to be MEASURED in Phase 0 and Phase 7; update docs/PROGRESS.md with real numbers):
| Metric | Target on Pi 5 | Laptop (dev) |
|---|---|---|
| Display / render FPS | >= 30 | >= 60 |
| Pose inference rate | >= 15 FPS (lite model) | >= 30 |
| End-to-end latency (camera -> screen) | <= 150 ms | <= 100 ms |
| Capture resolution | 640x480 (pose input downscaled to ~256 px) | 1280x720 |
| CPU temperature | < 80 C sustained (Pi 5 needs active cooling) | n/a |

Rules:
- Render loop and pose inference are DECOUPLED. The renderer draws every frame using the latest filtered pose; if pose is late, extrapolate gently (hold / short linear prediction), never block.
- Hot path (per frame) must NOT: read/write files, call the network, import modules, build new large numpy arrays, convert colors more than once, or log at INFO.
- Preallocate buffers and reuse them. Upload the video frame to the GPU texture once per new frame only.
- GPU budget: <= 50 draw calls, <= 20k vertices per garment, textures <= 1024x1024, one directional light, no shadows, no post-processing in the live path.
- Garment geometry is generated/loaded once at selection time (cache on disk), never per frame.
- Always profile before optimizing: `scripts/benchmark_pose.py`, `scripts/benchmark_render.py` (create in Phase 2). Report p50/p95 frame times, not just average FPS.
- If a feature breaks the budget, tell the user and propose a cheaper variant (lower rate, lower resolution, simpler shader). Do not silently degrade quality.
