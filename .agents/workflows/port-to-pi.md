---
description: Move the working laptop build to the Raspberry Pi 5 and verify it
---
1. Read docs/05_SETUP_RASPBERRY_PI.md and docs/10_PERFORMANCE_GUIDE.md.
2. Do NOT change laptop behavior. Add Pi differences only via config/pi.yaml or src/tryon/platform/.
3. On the Pi: create the environment, `pip install -r requirements-pi.txt`, run `python scripts/check_env.py` and `python scripts/check_gl.py`. Paste both outputs.
4. Run /benchmark with a video file first (no camera needed), then with the real camera source.
5. If a budget is missed, apply the optimization ladder in docs/10 IN ORDER and re-measure after each step. Record each step's effect in docs/PROGRESS.md.
6. Verify kiosk start (autostart), mirrored output on the TV, cool-down behavior after 30 minutes, and the offline cache.
