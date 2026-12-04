# DECISIONS (short ADRs: date, decision, why, alternatives)

## D-001 Procedural 3D garments instead of 2D overlay or neural try-on
Why: side views need 3D; neural try-on cannot run live on a Pi 5 without an accelerator; developer has no 3D modeling experience.
Alternatives: 2D warp (no side view), imported meshes (needs assets and skills), neural live (too heavy).

## D-002 Camera source abstraction (webcam / IP camera / video file)
Why: no camera budget for the Pi; allows testing and benchmarking without hardware.

## D-003 Laptop-only development and testing in Phases 0–6 (2026-12-04)
Decision: Develop and test exclusively on the Windows 11 laptop (HP ZBook G6) using its built-in webcam (`camera.source: 0`) for Phases 0–6; do not require the Raspberry Pi, a video file, or Pi benchmarks until Phase 7.
Why: Faster iteration for one junior developer without Pi camera hardware yet; keeps focus on delivering a working AR try-on pipeline first.
Constraint: The Raspberry Pi 5 performance budget (`.agents/rules/20-performance-budget.md`) stays active as a design constraint (lightweight code, decoupled threads, no heavy per-frame work, conservative OpenGL), and `requirements-pi.txt` / Pi hardware probes will be verified in Phase 7.
Alternatives: Cross-testing every phase on Pi with video files (slower loop, blocks Phase 0 without Pi setup).
