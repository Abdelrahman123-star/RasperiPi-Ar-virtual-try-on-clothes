# Plan: fit and occlusion from measurements, not guesses

Status: approved 2026-12-14. Steps 1-6 built (step 5 differs, see D-064). Not yet checked on a person. Written 2026-12-14 from the user's live screenshot.

## What is wrong, and how sure I am
| Problem | Cause | Evidence |
|---|---|---|
| Jagged holes in the sleeves | the depth arm cut-out (D-056) starts at a fixed 0.62 of the upper arm, and its round 7 cm end reaches back to 0.37. Real sleeves end at 0.61 (tshirt_001), 0.66 (tshirt_003), 0.88 (tshirt_004) | **Confirmed**: reproduced on the PC, numbers measured |
| Real white collar and neck gap visible | this shirt's neck opening is 16.8 cm wide (others 14.1 and 13.2); the mirror cannot remove the clothes you are really wearing | Width measured. Partly unavoidable |
| Jagged dark lines at the neck | suspected: the invisible neck and head shapes, whose size and position are fixed numbers, cut into the collar | **Not confirmed**: not reproduced without real data |
| Fit in the screenshot | the user is sitting, very close, hips not in the picture, so the hips are guessed by the tracker | Seen in the screenshot |

## Fixed numbers that are guesses today
Sleeve cut position, arm and hand thickness, "how far in front is in front", neck and head shape size,
body depth (taken as a share of shoulder width), distance to the person (estimated from their size in the
picture, although the sensor can read it).

## Steps
Each step ends with a number you can check. No step starts before the one above passes.

| # | Step | What becomes calculated | Pass mark |
|---|---|---|---|
| 1 | **Fix the sleeve holes** | cut-out starts where *this* garment's sleeve ends (read from its 3D mesh), with a flat end | on the reproduced pose: no cut pixel above the cuff |
| 2 | **Snapshot and replay** | key S saves one frame: picture, depth, tracked joints (only when you press it, stays in `data/captures/`, never committed). A script redraws it offline and scores it | same snapshot gives the same numbers every run |
| 3 | **Neck** | diagnose on your snapshots; neck shape sized from your measured neck width | no dark pixels inside the collar on all snapshots |
| 4 | **Your body from depth** | real distance every frame; shoulder, chest, waist and neck widths measured; garments scaled to them | widths within 3 cm of a tape measure |
| 5 | **Occlusion from depth** | an arm pixel stays visible only if the sensor reads it nearer than the shirt surface drawn at that pixel | arm across chest and arm held out both correct on snapshots |
| 6 | **Only dress when the data is good** | hips hidden or too close: show the message and fade the clothes instead of guessing | no garment drawn from guessed hips |

### Scores the replay prints
- **holes:** garment pixels removed where no arm is in front;
- **coverage:** share of your torso covered by the garment;
- **spill:** garment pixels outside your outline;
- **neck gap:** pixels between collar and neck.

## Files
`render/occlusion.py`, `render/garment_pass.py`, `render/renderer.py`, `shaders/garment.frag`, `body.py`,
`app.py`, new `capture.py` and `scripts/replay_capture.py`. No new dependencies. Each step: tests, quality
gate, FPS before and after.

## What I need from you
After step 2: about 8 snapshots, standing 1.8 to 2.5 m away with head and hips visible: arms down, arms out,
arms crossed, hand on chest, turned left, turned right, and two close to how you stood in the screenshot.
Then a tape measure reading of your shoulders, chest and neck for step 4.

## Limits that no plan removes
- The depth picture is 320x240, so edges are about 1 cm blocky at 2 m, and it reads nothing closer than 0.8 m.
- The sensor sees only your front; body depth at the back stays an assumption.
- Your real clothes stay visible wherever the virtual ones do not cover them (long sleeves under a T-shirt,
  a higher collar). For testing, wear a fitted short-sleeved top.
- **Raspberry Pi:** depth reading is Windows-only today, so steps 4 and 5 will not carry over to the Pi unless
  depth capture is also built for Linux. That is a separate decision.
- "Every clothing problem" cannot be promised. The scores show which ones remain.
