---
description: Start a roadmap phase safely (reads docs, produces a plan, waits for approval)
---
1. Read AGENTS.md, docs/00_PROJECT_BRIEF.md, docs/01_ARCHITECTURE.md, docs/02_ROADMAP_AND_PHASES.md and docs/PROGRESS.md.
2. Ask the user which phase number to start (or confirm it from docs/PROGRESS.md). Confirm the previous phase was marked "approved".
3. Create/checkout git branch `phase-<N>-<short-name>` (ask first if the working tree is dirty).
4. Write an implementation plan: files to create/modify, new dependencies (should be none), risks, test plan, and which scripts will produce measured numbers. Include the phase's Definition of Done copied from docs/02.
5. STOP and wait for the user's approval of the plan. Do not write code before approval.
6. After approval: implement in small commits, run the quality gate (see .agents/rules/50-testing-verification.md), update docs/PROGRESS.md, and report using the template at the bottom of docs/PROGRESS.md.
