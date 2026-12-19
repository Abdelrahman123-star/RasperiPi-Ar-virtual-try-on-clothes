# 02 — Roadmap and Phases (strict order; each phase has a Definition of Done)

Estimated total: about 14-16 weeks for one developer using the agent. Do NOT skip ahead.

## Phase 0 — Environment and probes (3-4 days)
- Create `.venv` on the Windows 11 laptop, install deps, and pin working laptop versions in `requirements.txt` (Pi versions will be verified and pinned in Phase 7; see `docs/DECISIONS.md` D-003).
- Run `scripts/check_pi.py`, `scripts/check_gl.py`, and `scripts/download_models.py` on the laptop.
- Run `scripts/benchmark_pose.py` on the laptop using the built-in webcam (`--source 0`).
DoD: Laptop environment, OpenGL probe, and webcam pose benchmark run cleanly; measured numbers and laptop GL/Python versions are recorded in `docs/PROGRESS.md`; quality gate (`ruff`, `pytest`) passes; Pi performance budget remains a design constraint while Pi hardware testing is deferred to Phase 7.

## Phase 1 — Live tracking, calibration, recording (1 week)
- FrameSource (webcam/URL/file), PoseTracker, One Euro smoothing, BodyModel (units, mirror, yaw, depth).
- Debug window drawing the skeleton. Calibration pose (stand facing camera, arms slightly away for 3 s) -> body measurements.
- `scripts/record_session.py` (explicit opt-in) saving video + landmarks for tests.
DoD: stable skeleton overlay at target FPS on the laptop; yaw tracks a 90 degree turn without flips for >= 90 percent of frames in a recorded test; unit tests for geometry/filters.

## Phase 2 — Renderer core (1.5 weeks)
- moderngl window, video background texture, perspective camera from `fov_horizontal_deg`.
- Draw debug capsules for limbs aligned to the real body; depth-only occluders working.
- `scripts/benchmark_render.py`.
DoD: capsules visibly track the body, including a 60 degree turn; render FPS measured on laptop and Pi.

## Phase 3 — Procedural garments v1 (2 weeks)
- Generator for t-shirt and pants (swept surfaces, analytic skin weights), fitted from measurements.
- Plain color shading; cached geometry.
DoD: t-shirt + pants follow the body in front and side views; no NaNs; vertex budget respected; tests pass; screenshots saved.

## Phase 4 — Occlusion, facing logic and stability (1 week)
- Occluder tuning, hysteresis for yaw/facing, jitter reduction, loss-of-tracking handling (fade out, hold last pose briefly).
DoD: arms-in-front case correct; no garment flicker on a recorded 60 s session (measure jitter in pixels).

## Phase 5 — Textures and patterns (1.5 weeks)
- Cutout (background removed) -> color + pattern swatch -> tiled texture; back panel rules; brightness-matched lighting.
DoD: at least solid, striped, checked and one printed-pattern garment look plausible on the body; texture memory within budget.

## Phase 6 — Wardrobe integration and outfits (2 weeks)
- docs/SCHEMA_NOTES.md from the phone repo; WardrobeRepository with Supabase + local folder; cache + background sync.
- Category -> generator mapping; layering (bottom, top, outer); selection UI (keyboard/mouse; touch-free gesture optional).
DoD: pick items from the real wardrobe and see a full outfit; app starts offline from the cache.
Status 2026-12-15: sync and cache are built; photo garments are built from a local folder. **Phase 6b** (below) connects the two.

## Phase 6b — Phone app wardrobe -> photo garments (not started; waits for front + back photos in the database)
- Download front + back for new items into `data/wardrobe_inputs/`, hide removed items, 60 s sync on the Pi. Details: docs/14 section 5.
DoD: a garment photographed in the phone app appears on the mirror within 2 minutes without touching the Pi; the mirror still starts offline from the cache.

## Phase 7 — Raspberry Pi port, optimization and kiosk (2 weeks)
- Follow docs/05 and docs/10; use `/port-to-pi` workflow.
DoD: budgets in docs/00 met or deviations documented honestly; 30 min soak test without crash/throttle; autostart works.
Status 2026-12-20: **In progress (running live on Pi 5 + TV + Xbox 360 Kinect v1).** Verified `OpenGL 3.1 Mesa / V3D 7.1.10.2` (all shaders compiled, `21.5 ms/frame` cam quad), `38 FPS` (`26 ms`) pose tracking, `43 C` CPU, and live mirror display. Remaining for DoD: verify cold-boot autostart, run 30-min soak test, and log full `pi_check` / live session numbers in `docs/PROGRESS.md`.

## Phase 8 — OPTIONAL photo mode (1-2 weeks)
- Snapshot -> offline/cloud GPU neural try-on -> shows photoreal image in seconds. Never in live loop. Only if Phases 0-7 are approved and time remains.

## Phase 9 — Evaluation, thesis material, demo (2 weeks)
- Benchmark tables, user test with 5+ people (fit/realism/latency questionnaire), limitations, demo video, final README.
DoD: results section of the thesis can be written from docs/PROGRESS.md alone.
