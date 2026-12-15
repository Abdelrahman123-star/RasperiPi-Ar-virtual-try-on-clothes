# Plan: a mirror you can use without a keyboard, using the Kinect depth sensor

Status: **approved 2026-12-10**; step 1 passed (95 % at 2.38 m); steps 2-3 built. On 2026-12-10 the user approved all remaining steps in advance (away). Physics and visual quality get their own plan later.

## Goal
Someone walks up, is told where to stand, is measured automatically, changes clothes with their hand,
and their real arms appear correctly in front of the clothes.

## What I checked first (2026-12-10, probe script, nothing saved)

| Check | Result |
|---|---|
| Colour + depth together, 640x480 | works: 30.2 and 29.3 FPS |
| New libraries needed | none (same `Kinect10.dll` we already use) |
| Lining depth up with the colour picture | works (SDK function), 1.7 ms per frame on the laptop |
| Depth quality in this scene | only 18 % of pixels had a reading, all between 0.80 and 1.00 m |

The last row is not good enough to judge yet. This sensor cannot read anything closer than about 0.8 m,
so a test with a person standing about 2 m away is the first thing to do.

## Steps (one commit each; I stop and report if a pass mark is missed)

| # | Step | Files | Pass mark |
|---|---|---|---|
| 1 | **Read depth** next to colour, matched pixel for pixel, kept as "latest frame wins". Optional: a camera without depth works as today | `platform/kinect_win.py`, `camera.py` | You stand at 2 m and your body has depth readings over at least 90 % of it; FPS on mains power before and after is reported |
| 2 | **Tell the person where to stand**: "Step back", "Come closer", "Move left/right", "Show your hips", "Perfect, hold still" in large text | new `guide.py`, `app.py` | Unit tests for each message; you see the right one when you try each mistake |
| 3 | **Measure automatically**, no C key: countdown when the position is good, real lengths from depth, measure again when a new person arrives | `body.py`, `app.py`, `guide.py` | Shoulder width within 3 cm of your tape measure, three tries in a row |
| 4 | **Real arms in front**: use depth to decide which pixels of an arm or hand are in front of the shirt, instead of the guessed shapes that cut holes | `render/renderer.py`, `render/garment_pass.py`, `shaders/garment.frag` | Arms across your stomach look like your arm, with no band-shaped hole; render FPS reported |
| 5 | **Change clothes with your hand**: two on-screen buttons (next top, next bottom) near the upper corners; hold your hand on one for 1 second | new `gestures.py`, `app.py` | Works 9 times out of 10; no accidental change during 2 minutes of normal moving |

## Design choices
- **Depth only decides near your arms.** Depth is noisy at edges and has gaps. Looking only around the
  tracked arms means a bad reading cannot eat the middle of the shirt. Where depth is missing, the
  current method is used.
- **Hold-to-press buttons, not swipes.** Swipes are easy to trigger by accident and need fast tracking.
- Keyboard keys stay, for you as the developer.

## Limits and risks
- **Raspberry Pi:** this depth code is Windows-only. Steps 2, 3 and 5 are written to work from the colour
  picture alone, with less accurate measuring. Pi depth would need a Linux driver (a new dependency, so
  a separate check and your approval). I have not tested any of the Kinect on a Pi.
- Sunlight blinds the Kinect depth sensor; very dark or shiny clothes may give gaps.
- Depth costs some speed. If render drops by more than 10 %, I will process it at 320x240.

## What I need from you
- About 2 m of clear space, the laptop on its charger, and a tape measure for your shoulders.
- A few short live checks. I will ask before recording anything; depth and video are not saved otherwise.

## Rules
Work on a branch `hands-free-depth`; `ruff`, `ruff format --check`, `pytest` after every step;
`PROGRESS.md` and `DECISIONS.md` updated. This comes before the roadmap's Pi port, and that will be
recorded. Done when you use the mirror without touching the laptop and write "approved".
