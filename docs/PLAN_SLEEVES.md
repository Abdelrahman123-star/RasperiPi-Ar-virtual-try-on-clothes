# Plan: stop the T-shirt sleeves glitching

Status: **approved and built 2026-12-10**; results in `PROGRESS.md`. Waiting for the on-body check.

## What I found (measured offline, not seen on your live video)

| # | Cause | Evidence |
|---|---|---|
| 1 | Your saved body measurements are impossible | `data/cache/body_profile.json` (written today 17:26): torso 163 cm, thigh 122 cm, upper arm 57 cm, forearm 18 cm. Calibration accepted it |
| 2 | A sleeve spins when your arm points at the camera | About 2 degrees of tracking noise turns the sleeve by up to **145 degrees** between frames (11 degrees with the arm down) |
| 3 | A sleeve jumps when the elbow is hard to see | Elbow confidence going from 0.46 to 0.44 moves the sleeve **75 degrees** at once |
| 4 | Sleeves balloon or turn into rings with arms raised or forward | Rendered with a normal body: fine with arms down or at 45 degrees, bad at T pose, up and forward |

## Do this now (takes a minute)

Remove the bad measurements. The app then measures you again by itself each time it starts:

```
Remove-Item data\cache\body_profile.json
```

Do not press **C** unless your head, hips and arms are all in view. This also affects the jeans.

## Steps

| Step | Change | Files | Pass mark |
|---|---|---|---|
| 1 | Calibration refuses impossible bodies, and a bad saved file is ignored with a message | `body.py`, `app.py` | Today's bad file is rejected |
| 2 | Turn the sleeve with the arm by the shortest rotation, so it cannot spin | `garments/skeleton.py` | 145 degrees drops below 20 |
| 3 | Fade between "tracked arm" and "hanging arm" instead of switching | `garments/skeleton.py` | No jump above 20 degrees |
| 4 | Softer shoulder joint on short sleeves, so raised arms do not balloon | `reconstruct/tshirt.py` (clothes rebuild by themselves) | Before/after pictures of the six arm poses |

Steps 1 to 3 target the glitching and come first. Step 4 changes the shape; it will improve, but a
real fabric fold at a raised shoulder is beyond this simple skeleton.

## How it will be checked

- A test for each step, then `ruff check .`, `ruff format --check .`, `pytest -q`.
- The same arm poses rendered before and after.
- One short Kinect recording of you moving your arms, to compare on real tracking. **I will ask before
  recording**; it stays on this PC.
- Render and pose FPS reported. Steps 2 and 3 add only a few arithmetic operations per frame.

**Not in this plan:** the hole your hand cuts in the shirt when it is in front of your chest (that is
intended, so your hand shows), colours, and the faint bands on light shirts.

**Done when:** you move your arms in front of the mirror and write "approved".
