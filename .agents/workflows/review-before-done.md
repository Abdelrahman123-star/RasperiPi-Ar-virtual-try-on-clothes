---
description: Run the quality gate and produce an honest completion report
---
1. Run `ruff check .` and `ruff format --check .`; fix issues.
2. Run `pytest -q`; paste the summary line.
3. Run the scripts relevant to this task (e.g. `python scripts/benchmark_pose.py --seconds 20`) and paste the key numbers with the machine name (Laptop or Pi 5).
4. Check the hot-path rules in .agents/rules/20-performance-budget.md against the diff (`git diff --stat` then review): no I/O, no big allocations, no blocking calls per frame.
5. Check no secrets or personal images are staged (`git status`, `git diff --cached`).
6. Update docs/PROGRESS.md and docs/DECISIONS.md.
7. Report: What changed / What was verified (with evidence) / What was NOT verified / Known limitations / Suggested next step. Never claim verification you did not perform.
