---
description: Measure pose and render performance and record the numbers
---
1. Ask which machine this is running on (Laptop or Pi 5) if not obvious (`python scripts/check_env.py` prints it).
2. Run `python scripts/benchmark_pose.py --source <video-or-camera> --seconds 20 --warmup 3`.
3. If the renderer exists, run `python scripts/benchmark_render.py --seconds 20`.
4. On the Pi also record CPU temperature and throttling state: `vcgencmd measure_temp` and `vcgencmd get_throttled` (0x0 = no throttling).
5. Append a dated table row to docs/PROGRESS.md "Benchmarks" with: machine, resolution, model, FPS, p50/p95 ms, temp. Compare with the budget table in .agents/rules/20-performance-budget.md and say plainly whether it passes.
