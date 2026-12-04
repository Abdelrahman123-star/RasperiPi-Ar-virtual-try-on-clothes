# Testing & verification
- Framework: pytest. Tests in `tests/`. Run `pytest -q` before saying done.
- Camera-free testing is mandatory: geometry, filters, config, garment generation, and UV mapping must be tested with synthetic data. Use recorded sessions (`data/recordings/*.json` landmarks) as golden inputs once available.
- Hardware-dependent checks (real camera, GPU window, Pi) are done via scripts in `scripts/` and reported as MEASURED output with the machine name (Laptop or Pi 5).
- A bug fix starts with a failing test that reproduces it.
- Never weaken or delete a test to make it pass. If a test is wrong, explain why and ask.
- Visual checks: save a screenshot or short clip to `data/recordings/` or `docs/media/` (no faces in committed media) and describe what to look for.
- Definition of Done for ANY task: (1) code + tests, (2) ruff clean, (3) pytest green, (4) script run output pasted, (5) docs/PROGRESS.md updated, (6) limitations listed honestly.
