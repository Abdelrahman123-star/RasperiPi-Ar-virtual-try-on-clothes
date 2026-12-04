# Ready-to-paste prompts for Antigravity (one at a time; wait for the report before the next)

## Prompt 0 — Bootstrap (Phase 0)
Read AGENTS.md and every file in docs/ (00 to 13) and .agents/rules/. Then run the /start-phase workflow for Phase 0 (Environment and probes). Give me the plan first and wait for my approval. Do not write code before I approve. I am a junior developer on Windows 11 (HP ZBook G6) with a Raspberry Pi 5 (16 GB) as the final target and no camera for the Pi yet, so everything must be testable with video files.

## Prompt 0b — After approval
Implement the approved Phase 0 plan. Install dependencies in a venv, run scripts/check_env.py, scripts/check_gl.py, scripts/download_models.py and scripts/benchmark_pose.py (use the test video I put in assets/test_videos/). Run /review-before-done and report with the template in docs/PROGRESS.md. Do not start Phase 1.

## Prompt 1 — Phase 1 (only after I wrote "approved" for Phase 0)
Run /start-phase for Phase 1 (Live tracking, calibration, recording). Plan first, wait for approval.

## Prompt 2 — Phase 2
Run /start-phase for Phase 2 (Renderer core). Before writing shaders, read the GL version I recorded in docs/PROGRESS.md and stay inside it. Plan first.

## Prompt 3 — Phase 3
Run /start-phase for Phase 3 (Procedural garments v1: t-shirt + pants). Plan first. Include the geometry math for the rings and skin weights in the plan so I can learn it.

## Prompt 4+ 
Same pattern: "Run /start-phase for Phase N". Phase 6 requires docs/SCHEMA_NOTES.md to be filled from my phone-app repo (read-only).

## When something breaks
Stop adding features. Reproduce with a failing test or a script, show me the exact error output, explain the root cause in simple words, propose the smallest fix, then wait for my OK.

## When you want a review
Run /review-before-done and also list any place where you were unsure or guessed. Do not claim anything is verified unless you ran it and pasted the output.
