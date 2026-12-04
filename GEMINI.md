# AGENTS.md — AR Virtual Try-On Mirror (always active — read fully before every task)

## Mission
Real-time AR mirror: camera -> body tracking -> 3D garments from the user's Supabase wardrobe rendered on the body.
Garments must follow the body while moving, including turning to the side. Full outfits (top + bottom + outer layer).
Prototype on a Windows 11 laptop (HP ZBook G6, NVIDIA T1000), final target: Raspberry Pi 5 (16 GB, NO AI accelerator) driving a TV.
This is a graduation project by ONE junior developer: simplicity, reliability, measurable results and documented decisions beat cleverness.

## Read first (in this order)
1. docs/00_PROJECT_BRIEF.md  2. docs/01_ARCHITECTURE.md  3. docs/02_ROADMAP_AND_PHASES.md  4. docs/PROGRESS.md
Other rules are in .agents/rules/*.md and are also active. Slash-workflows are in .agents/workflows/.

## Non-negotiable rules
1. ONE PHASE AT A TIME (docs/02). Never start the next phase until the current Definition of Done (DoD) is met AND the user writes "approved". No unrequested features. No refactors outside the task.
2. PLAN FIRST. For anything bigger than a one-file fix, produce a short plan (files to touch, risks, how it will be tested) and wait for approval before coding.
3. PI-FIRST PERFORMANCE. Respect the budgets in .agents/rules/20-performance-budget.md. Never put disk I/O, network I/O, large allocations or blocking calls in the per-frame path. Measure with scripts/, never guess.
4. NO CLOUD / NO AI-API CALLS IN THE LIVE LOOP. The live loop runs fully offline on-device. (An optional "photo mode" in Phase 8 may call a server; it is never part of the live loop.)
5. CROSS-PLATFORM. Must run on Windows 11 and Raspberry Pi OS 64-bit (aarch64). Use pathlib. Platform-specific code lives ONLY in src/tryon/platform/.
6. DEPENDENCIES. Only those listed in docs/03_TECH_STACK.md. A new dependency needs user approval + proof a wheel exists for Windows AND linux aarch64. Pin versions.
7. NEVER GUESS APIs OR SCHEMAS. Check the installed version (`pip show`, `help()`), write a tiny probe script, or ask. Never invent Supabase tables/columns: read the phone-app repo / migrations or ask the user.
8. PHONE-APP REPO IS READ-ONLY. Database access from this project is READ-ONLY. NEVER use the service_role key. Secrets only in `.env` (gitignored); never print or log secrets.
9. PRIVACY. Camera frames are never saved or uploaded, except when the user explicitly runs scripts/record_session.py.
10. QUALITY GATE before saying "done": `ruff check .`, `ruff format --check .`, `pytest -q`, and run the relevant script. Show the real output. If something could not be run (no camera, no Pi), say so explicitly. NEVER claim something was verified when it was not.
11. HONESTY. Report failures, limitations and MEASURED numbers (FPS, latency). No faked results, no hardcoded demo output, no mock objects standing in for real features in production code.
12. DOCS. At the end of every task update docs/PROGRESS.md (what changed, measured numbers, open issues). Record non-obvious choices in docs/DECISIONS.md (3-6 lines each).
13. GIT. Branch per phase `phase-N-name`; small conventional commits. Never force-push. Never run destructive commands (rm -rf, git reset --hard, dropping data) without asking.
14. ASK, DON'T ASSUME. If a requirement is ambiguous or you are blocked, ask ONE concise question with options.
15. COMMUNICATION. Code/comments/docs in English. Explain to the user in simple, clear English: they are a junior developer, so say WHY for non-obvious choices.

## Architecture invariants (details in docs/01)
- Pipeline: FrameSource -> PoseTracker -> BodyModel (smoothed, metric) -> GarmentRig -> Renderer -> Display.
- Threads: capture thread, inference thread, main/render thread. Latest-frame-wins queues, never unbounded queues.
- Units: meters, right-handed, Y-up (see .agents/rules/30-geometry-conventions.md).
- Renderer and pose tracker sit behind small interfaces so they can be swapped if the Pi cannot run them.
