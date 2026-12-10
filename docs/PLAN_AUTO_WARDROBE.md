# Plan: add photos, get a wearable garment automatically

Status: **approved and built 2026-12-10**; results in `PROGRESS.md`. Waiting for the on-body check.

**Goal:** you copy two photos into a folder. A short while later the garment is either on the mirror,
or you are told in plain words why not and what to do.

## Part 0: How to take the photos (do this now)

- One plain sheet in a colour that is **not on the garment**. For black trousers with white stripes,
  use a coloured sheet, not a white one.
- **Nothing else in the picture** (no other clothes, phone, charger or floor).
- The whole garment visible, with some sheet around every side.
- Phone straight above it, daylight or bright room light, no flash, no strong shadow.
- T-shirt or jacket: sleeves spread a little away from the body.
- Trousers: legs apart, with sheet visible between them all the way up.
- Take a **real back photo** (turn the garment over).

Put them here, named exactly `front.jpg` and `back.jpg`:

```
data/wardrobe_inputs/tshirt_001/
data/wardrobe_inputs/jeans_001/      (any long trousers)
data/wardrobe_inputs/jacket_001/
data/wardrobe_inputs/dress_001/
```

The word at the start of the folder name tells the program the type. Next ones are `_002`, `_003`.

**Not supported:** shirt, long-sleeve top, hoodie, sweater, coat, blazer, skirt, shorts. Each needs a
new 3D template, which is not part of this plan.

## What happens today, and the gaps

Already works: the app builds new or changed photos at start and checks the folder while running.
On this PC a build took 10 s for the T-shirt and 20 s for the trousers.

Gaps (from reading the code):
1. If the app starts with no garments, ones added while it runs are built but not shown until restart.
2. Removing a photo folder does not remove the garment from the mirror.
3. If new photos in an existing folder fail, the old garment stays and looks like success.
4. The reason for a failure appears only in the terminal log.

## Part A: Make it dependable (first)

| Step | Change | Files |
|---|---|---|
| A1 | New garments appear even if the app started empty | `app.py` |
| A2 | Hide garments whose photo folder is gone, or whose newest photos failed. Nothing is deleted | `reconstruct/pipeline.py`, `garments/halo_outfits.py` |
| A3 | `data/wardrobe/REPORT.txt` after every build: Ready / Ready with warnings / Failed, with what to do | `reconstruct/` |
| A4 | A short message on the mirror when an item is building or failed | `app.py` |
| A5 | Clear warnings for: same front and back photo, garment cut off, other things in the picture | `reconstruct/` |

## Part B: Make the result look right (second)

| Step | Problem | Measured cause | Fix |
|---|---|---|---|
| B1 | White trouser stripes vanish | Texture clean-up removed 45,420 of 63,611 bright pixels (71 %): it reads white near the edge as bed sheet | Keep long stripes; remove only real background fringe |
| B2 | Ridge across the T-shirt chest | Shirt half-width jumps from 23.7 to 25.9 cm for about 1 cm at the armpit | Smooth the width there |
| B3 | Trousers bulge at the hips | Leg tubes were about 3 cm wider than the hip section (the crotch-height guess was not the cause) | Widen the hips smoothly into the legs |

After B, the builder version goes up so all your clothes rebuild by themselves.

## How it will be checked

- A test for every step above, then `ruff check .`, `ruff format --check .`, `pytest -q`.
- Each of your new garments: I look at its preview image before saying it works.
- A short Kinect run: render and pose FPS reported. Building happens outside the live loop.

**Risks:** keeping stripes could let some sheet colour back onto garment edges (a test covers this).
Not measured on the Raspberry Pi; building will be slower there.

**Done when:** you add a new item while the mirror is running, see it on yourself, and write "approved".
