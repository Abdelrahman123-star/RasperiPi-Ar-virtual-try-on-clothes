# 00 — Project Brief

## One sentence
A smart mirror: stand in front of a camera, pick clothes from your digital wardrobe, and see them on your body in real time — moving with you, including when you turn to the side.

## Context
- Developer: ONE junior full-stack engineer (Python chosen for this project). Graduation project: it must be a REAL working AR try-on, not a mock.
- Existing system: a phone app (React Native, separate repo) where you photograph a garment; a cloud API recognizes it (DeepFashion2 category, Fashion-CLIP subtype, colours, pattern) and saves it to the user's wardrobe in Supabase. Today it stores one cropped photo per item; the team decided (2026-12-17) that it will store a front and a back photo, implemented later. The current focus of this repo is two photos -> AR try-on. The mirror signs in to the same account and shows those clothes. Full flow, gaps and open decisions: `docs/14_PHONE_TO_MIRROR.md`.
- Dev machine: HP ZBook G6, Windows 11, NVIDIA Quadro T1000 (4 GB VRAM class, so heavy neural models are NOT run locally).
- Target machine: Raspberry Pi 5, 16 GB RAM, Raspberry Pi OS 64-bit, connected to a TV, keyboard and mouse. NO AI accelerator (too expensive). Development camera: Xbox 360 Kinect v1 on Windows (colour + depth; depth is Windows-only for now). The Pi camera is not decided (see docs/05 and the Pi risk in docs/12).

## Scope
IN:
- Real-time body tracking from a single RGB camera
- 3D garments (procedural) following the body; front and side views (about +/-80 degrees of turn)
- Full outfits: bottom + top + optional outer layer, switchable in about 3 seconds
- Garments built from the user's own wardrobe photos (3D garment from photos, `docs/07`/`GARMENT_RECONSTRUCTION_ARCHITECTURE.md`) and loaded from the Supabase wardrobe of the signed-in account, cached for offline use (`docs/14`)
- Runs on Windows (development) and Raspberry Pi 5 (final, kiosk mode)
- Measured performance report and an honest limitations list for the thesis

OUT (unless the user explicitly adds them later):
- Cloth physics simulation, photo-realistic wrinkles, multi-person tracking
- Exact reproduction of logos/prints on all sides
- Perfect back-view tracking (best effort; see docs/06)
- Writing to the database, editing the phone app (storing front + back photos is phone-app work planned for later; see `docs/14` section 4)

## Success criteria (measurable)
1. On the laptop: >= 60 render FPS, >= 30 pose FPS at 1280x720.
2. On the Pi 5: >= 30 render FPS, >= 15 pose FPS at 640x480, end-to-end latency <= 150 ms (measured, not claimed).
3. Garment stays attached to the torso/limbs while the user walks, raises arms, and turns to either side up to about 80 degrees without visible jumping (smoothing verified on recorded sessions).
4. Arms/hands correctly appear in front of the garment when raised in front of the chest (occlusion proxies).
5. At least 6 garment types (t-shirt, long sleeve, hoodie, jacket, pants, shorts) plus skirt/dress if time allows, with full-outfit layering.
6. Wardrobe sync works; app still starts offline using the cache.
7. Documentation + benchmark table + short demo video.

## Quality honesty
This is a 3D overlay system, not a generative neural try-on. Realism comes from correct motion, fit, occlusion and lighting, not from simulated fabric. A neural "photo mode" is an optional Phase 8 extra and is never part of the live loop.
