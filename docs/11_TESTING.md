# 11 — Testing and verification

- `pytest -q` must be green before any "done".
- Unit tests (no hardware): filters, config merge, geometry/yaw/depth math, mirror handling, garment generation (vertex counts, NaN checks, skin weights), UV split, wardrobe cache logic (using LocalFolderWardrobe).
- Golden tests: recorded landmark JSON -> expected yaw ranges, jitter below a threshold.
- Hardware scripts (report measured output with the machine name): `check_env.py`, `check_gl.py`, `benchmark_pose.py`, `benchmark_render.py`, `record_session.py`.
- Visual acceptance checklist (screenshots in `docs/media/`, no faces committed): standing front; arms raised; walking; turn left 90; turn right 90; sit (should degrade gracefully); leave frame and return.
- User test (Phase 9): at least 5 people rate realism, fit, latency (1-5) and give comments; report mean and spread.
- Soak test (Pi): 30 minutes running; log max temperature, throttle flags, memory growth.
