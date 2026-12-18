# What only you can check (2026-12-10)

Run the mirror (close `check_depth.py` first, only one program can use the Kinect):

```powershell
.venv\Scripts\python.exe -m tryon.app --profile kinect
```

Stand about 2 to 2.5 m away, with your head and hips in the picture.

## Live checks (about 10 minutes)
| # | Do this | Pass | Result |
|---|---|---|---|
| 1 | Walk in, step too close, step back | the messages make sense and go away | |
| 2 | Hold still; compare the shown shoulder width with a tape measure, three times | within 3 cm each time | |
| 3 | Cross your arms over your stomach; put a hand on your chest | you see your real arm, no band-shaped hole | |
| 4 | Hold a hand on the "Next" button, ten times | at least 9 work | |
| 5 | Move normally for 2 minutes without trying to press | no accidental change | |
| 6 | Hold your arms out, then let them hang; turn and lean | sleeves look like they have weight, nothing jumps | |
| 7 | Look at each shirt (G) | colours look like the real ones, no rings or stripes | |

For anything that fails, a screenshot plus one sentence is enough.

## Added 2026-12-14 (fit from depth)
| # | Do this | Pass | Result |
|---|---|---|---|
| 8 | Stand 2 m away, hold still until it says your shoulder width; compare chest and neck in the log with a tape | within 3 cm | |
| 9 | Hold a hand on "Photo" (or press S), 8 times, each with another pose (arms down, out, crossed, hand on chest, turned left, turned right, two close up), then run `python scripts/replay_capture.py --out data/captures/redrawn` | holes 0 in every line | |
| 10 | Sit close to the camera, then stand back | clothes disappear with a message, then come back | |

## Decisions waiting for you
- Merge the branch `hands-free-depth` into `main` (after the checks).
- Push to GitHub: the branch `Abdelrahman` is pushed; the fit-from-depth commits are not yet.

## Roadmap items that need things I do not have
- **Phase 7 (Raspberry Pi):** needs the Pi. Start with `docs/05_SETUP_RASPBERRY_PI.md`.
- **Phase 8 (optional photo mode):** needs a server or cloud service that would receive photos of people. Not built.
- **Phase 9 (evaluation):** needs at least 5 people. Sheet below.

## Phase 9 user test sheet
Tell each person first that the camera picture is shown live and nothing is saved.
Task: step in front of the mirror, try three outfits using only your hands. Give no other help.

| Person | Height | Got measured without help? (y/n) | Changed outfit without help? (y/n) | Time to first change (s) | Fit looks right (1-5) | Looks real (1-5) | Follows movement (1-5) | Delay is acceptable (1-5) | Comment |
|---|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | | |
| 2 | | | | | | | | | |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |
| 5 | | | | | | | | | |
