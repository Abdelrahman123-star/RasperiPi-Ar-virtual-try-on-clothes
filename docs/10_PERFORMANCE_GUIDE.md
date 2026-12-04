# 10 — Performance guide (Raspberry Pi 5)

Measure first (`/benchmark`). Then apply this ladder IN ORDER, re-measuring after each step, stopping when the budget in .agents/rules/20-performance-budget.md is met:
1. Capture at 640x480 (or lower) and downscale to ~256 px for pose.
2. Use the `lite` pose model and `num_poses=1`.
3. Run inference in its own thread (LIVE_STREAM mode); render uses the latest pose.
4. Run pose on every 2nd frame and interpolate/extrapolate between results.
5. Disable segmentation mask if not needed (it costs time); use occluder proxies only.
6. Render at 1280x720 and let the GPU scale to the TV.
7. Reduce garment vertex counts; reduce bone count; texture 512x512.
8. Pin the process/threads and make sure the Pi is cooled (`vcgencmd get_throttled` must be 0x0 under load).
9. If still short: lower pose rate target to ~12 FPS with stronger prediction, or evaluate an ONNX pose model (docs/12). Report the trade-off honestly.

Profiling tips: time each stage with `time.perf_counter()` into a ring buffer, report p50/p95; log once per second at DEBUG. Do not use `print` in the hot path.

Latency budget (Pi, target <= 150 ms): capture ~33 ms + inference ~50 ms + smoothing/prediction ~5 ms + render/display ~33 ms + camera/IP-stream overhead. IP cameras add latency: measure it with a stopwatch test (film a running timer on a phone next to the screen).
