# Integration implementation report (phase 7a, AR realism)

Branch: `phase-7a-ar-realism`. Audit and repository decisions: `docs/THIRD_PARTY_INTEGRATION_AUDIT.md`.
Each stage is appended here when it is finished. Numbers are measured on the HP ZBook G6 (Windows 11, Intel
graphics, built-in webcam delivering ~20 FPS) unless stated otherwise.

---

## Stage 1: body segmentation and body-part regions (2026-12-08)

### What was built
| File | Content |
|---|---|
| `src/tryon/segmentation.py` (new) | `MediaPipeMulticlassSegmenter` (class model wrapper), `SegmentationWorker` (latest-frame-wins thread), `BodyPartLabeler` (pose-guided, confidence-aware part estimate), `SegmentationPipeline` (called from the existing inference thread), person crop (`person_roi`, `map_roi_result`), debug panels. |
| `src/tryon/app.py` | `InferenceWorker` takes an optional `segmentation` pipeline (no behaviour change when it is `None`); `--segmentation {config,off,thread,inline,geometry}`; `--gil-switch-ms`; `runtime.gil_switch_interval_ms`; segmentation timing in the session summary. |
| `src/tryon/platform/__init__.py` | `process_rss_bytes()` (Windows psapi / Linux `/proc`) for memory measurements without adding `psutil`. |
| `config/default.yaml` | `segmentation:` section (**`enabled: false`**) and `runtime:` section (**`gil_switch_interval_ms: null`**, i.e. unchanged). |
| `scripts/download_models.py` | `--model segmenter`; fixed the corrupted message `"Already presXbox One Kinect v2ent"`. |
| `scripts/evaluate_segmentation.py` (new) | Live webcam evaluation with the app's real classes, all modes, debug window with movement prompts, JSON report. |
| `scripts/compare_segmentation.py` (new) | Frame-identical, repeatable comparison of variants on a recorded video. |
| `tests/test_segmentation.py` (new) | 36 tests: mask dimensions, class mapping, coordinate alignment (incl. crop mapping), confidence, overlap/depth, crossed arms, missing landmarks/masks/poses, class-hint rules, scheduling (stale frames dropped), config, CLI, real-model smoke test. |
| `.gitignore` | `models/*.tflite`. |

Nothing is connected to the renderer yet (that is Stage 6). With the default config the app behaves exactly as before.

### Model and license
`selfie_multiclass_256x256.tflite` (float32, 16,371,837 bytes, SHA-256 `c6748b12…e0e0`), downloaded from Google's
`mediapipe-models` bucket; identical hash to the Hugging Face `litert-community` copy. License **Apache-2.0** (model card
metadata, quoting Google's model-card PDF). Model card scope notes: intended for real-time human segmentation; surveillance
and identity recognition are out of scope; **not suitable where pixel-perfect masks are required**; reported IoU 77.2%
overall, 68.3–79.2% across skin tones. Recorded in `assets/LICENSES.md`. No new pip dependency.

### Reused, adapted, independent
- **Adapted idea (Drakit0 Try-On, MIT):** use the multiclass selfie segmenter and its class indices. No code copied
  (their wrapper also targets the legacy `mp.solutions` API and a Streamlit loop).
- **Not reused:** Drakit0's One Euro filter (ignores measured `dt`; HALO's `filters.py` is kept), its 2D compositing.
- **Independent:** person crop, part labelling, confidence model, depth ordering, scheduling, evaluation scripts.

### How the part map works (and what it is not)
The class model only knows background / hair / body-skin / face-skin / clothes / others. Body parts are **estimated**:
1. Person pixels come from the pose model's own mask (same frame as the landmarks, so they are aligned).
2. Each available part is a 2D capsule around its bone (torso = shoulder/hip quad). Cost = normalized distance to the capsule.
3. **Depth is never read from segmentation.** Where capsules overlap (arm across the chest, crossed arms), a depth term
   from pose landmark depth (MediaPipe world z, interpolated along the bone and across the torso surface) makes the
   part that is in front cheaper.
4. Weakly visible landmarks (0.2–0.6) are kept with a cost penalty and lower confidence; below 0.2 the part is
   excluded. Shoulders missing: the whole map is invalid (all person pixels UNKNOWN).
5. Class hints (face/hair → head, body-skin → not torso, clothes → not hand) are weighted by
   `exp(-age/0.2 s) · exp(-joint motion/6 px)`, so a stale mask during fast motion has almost no effect.
6. Confidence = cost margin to the second-best part × part visibility × person probability. Pixels with no
   good part become **UNKNOWN** instead of being forced into one (e.g. a loose coat or a wide headscarf).
7. A small hysteresis bonus for last frame's label reduces boundary flicker.

### Performance (measured)
Class model: init 20–24 ms after the file is cached (first-ever load ~230 ms); inference **p50 86–97 ms, p95 92–104 ms**,
independent of input size (it always runs at 256×256). Google publishes no float16/int8 variant (404). Person crop
preparation: p50 1.6 ms, p95 1.8 ms.

Live `evaluate_segmentation.py` (person in frame, 20 s per mode, real pipeline classes, script main loop sleeps 4 ms):

| Mode | pose updates/s | pose gap p95 / max | class p50/p95 | frames dropped (not queued) | label p50/p95 | RSS after setup / peak |
|---|---|---|---|---|---|---|
| off | 20.1 | 67 / 75 ms | – | – | – | 174 / 251 MB |
| geometry | 20.1 | 67 / 93 ms | – | – | 2.8 / 3.6 ms | 216 / 274 MB |
| thread | 22.2 | 60 / 79 ms | 88 / 96 ms | 255 of 503 | 2.2 / 2.8 ms | 264 / 401 MB |
| inline (every 3rd) | 16.9 | **150 / 173 ms** | 89 / 96 ms | 0 | 2.3 / 4.1 ms | 279 / 403 MB |

Modes ran one after another in one process, so RSS includes earlier modes; the class model adds roughly +50 MB after
setup and +125 MB peak. **Inline is rejected:** it blocks pose for ~90 ms every third frame (visible stutter).

Real app (`python -m tryon.app --profile laptop --standalone --duration 25`, GL renderer, person in frame):

| Segmentation | GIL switch | render FPS | pose FPS | pose infer p50 / p95 | class p50/p95 | label p50 / p95 |
|---|---|---|---|---|---|---|
| off | 5 ms (default) | 143.2 | 20.2 | 21.7 / 29.8 ms | – | – |
| thread | 5 ms (default) | 142.4 | **16.6** | 20.4 / 30.0 ms | 94 / 103 ms | **33.4 / 53.7 ms** |
| off | 0.5 ms | 143.9 | 20.2 | **15.3 / 15.8 ms** | – | – |
| thread | 0.5 ms | 140.2 | **20.3** | 15.2 / 17.0 ms | 94 / 99 ms | **4.9 / 8.4 ms** |
| geometry | 0.5 ms | 124.9 | 20.2 | 15.4 / 15.9 ms | – | 3.8 / 4.2 ms |

(One run each; the 124.9 render FPS in the geometry run was not reproduced and may be noise.)

Why labelling took 33–51 ms inside the app but 2–3 ms in scripts: a `cProfile` taken inside the app showed the render thread
spending 3.66 s of an 11.2 s window in `moderngl.Framebuffer.use` (~0.6 ms per call) while the labeller waited.
moderngl holds the GIL during GL calls, so the 144 FPS render loop starves the inference thread. This is **pre-existing**
(it is also why pose inference takes ~21 ms in the app vs ~10 ms standalone). Vectorizing the labeller (all capsules in one
broadcast) did not fix it; a 0.5 ms switch interval did. It is implemented as an **opt-in** setting
(`runtime.gil_switch_interval_ms`, default `null`) because it changes the whole process. Fixing the renderer's GIL use belongs
in Stage 6.

### Visual quality (measured)
Frame-identical comparison on the Stage 0 recording (`data/recordings/stage0_webcam_motion_20261206.mp4`, 448 frames,
person sitting close to the camera wearing a patterned headscarf and long robe; 404 front-facing, 44 turned ≥30°):

| Variant | UNKNOWN share (front / turned) | confidence | flicker mean / p95 (front) | nose = face-skin | hand centre = skin | class "person" outside pose mask (front / turned) | class vs pose person IoU (front / turned) |
|---|---|---|---|---|---|---|---|
| geometry only | 7.8% / 28.7% | 0.760 | 0.061 / 0.22 | – | – | – | – |
| class on downscaled frame | 7.8% / 29.9% | 0.768 | 0.059 / 0.21 | 0.86 / 0.30 | 0.92 / 0.86 | 2.0% / 39.2% | 0.94 / 0.53 |
| **class on person crop** | 7.8% / 29.5% | 0.768 | 0.058 / 0.21 | **0.89 / 0.36** | 0.92 / 0.86 | 2.0% / **19.9%** | 0.94 / **0.62** |

Fixes made because of real data (each was visible in the debug images):
1. **Headscarf became UNKNOWN.** A first rule "clothes are not head" pushed the headscarf (correctly classed *clothes*) out of the
   head region (UNKNOWN 9.6% → 20%). Removed; a regression test now requires head coverings to stay HEAD.
2. **Forearms/hands vanished.** Wrist visibility was < 0.5 in 66–83% of the recording even when hands were clearly visible,
   so a hard 0.5 cut removed forearms and hands. Replaced by the soft-visibility penalty (front UNKNOWN 9.6% → 7.8%).
3. **Tiny person for the class model.** At mirror distance a selfie model on a 256×144 thumbnail labelled face and hands as
   clothes and floor patches as clothes. The person crop halves false person pixels when turned (39% → 20%).
4. **Crop too tight on close-ups** cut the head (artefact band on the forehead); padding and head room were increased.

Live webcam (`evaluate_segmentation.py`, standing in a different room, 20 s per mode): UNKNOWN 6.4–7.5%, confidence
0.82–0.85, flicker mean 0.051–0.056 (p95 0.17–0.21), valid maps 100%. Class mask age p50 157 ms in thread mode, so the
class-hint weight averaged only 0.15: in the live loop the class model is a weak hint, by design.

### Evidence (local only, not committed: they show the user's face)
- Live 2×2 grids (webcam | **BEFORE** pose person mask | **AFTER** classes | **AFTER** parts):
  `data/recordings/seg_stage1/thread_03.png` (standing, arms down), `thread_04.png` (hands raised), `inline_03.png`.
- Frame-identical comparisons (webcam | classes full frame | classes person crop | parts geometry | parts with crop hint):
  `data/recordings/seg_stage1_compare/compare_0241.png` (headscarf, front), `compare_0713.png` (turned, extended forearm),
  `compare_0503.png` (hand at the mouth, hardest case).
- JSON reports: `data/recordings/seg_stage1/report_20261208_062314.json`,
  `data/recordings/seg_stage1_compare/compare_20261208_063838.json`.

### Limitations (honest)
- The part map is an estimate from bones, not a learned part segmentation. Loose clothing beyond the body capsules
  (open coats, wide headscarves, robes) is UNKNOWN; downstream stages must treat UNKNOWN conservatively.
- Turned frames (≥30°) are weak for every variant: ~29% UNKNOWN and ~21% flicker (only 44 such frames in the recording).
- Hand-near-face (`compare_0503.png`) produces fragmented labels around the neck; fingers over the face partly stay HEAD.
- The class model is ~90 ms and ~150 ms old when used; during fast motion its hint is nearly ignored.
- Long hair falling over the chest is pushed away from TORSO by the hair hint; visually it *is* in front of the garment,
  which Stage 6 must decide how to handle.
- No hand-labelled ground truth exists; class quality is measured with proxies (hand/nose landmark pixels, overlap with the pose mask).
- The 907 ms pose gap seen once in the first live thread run did not reproduce in the one later live evaluation run
  (max gap 79 ms); the app runs do not record gaps. Cause unknown.
- Raspberry Pi cost not measured (out of scope). At ~90 ms on a laptop CPU the class model will be far slower on a Pi 5;
  `geometry` mode (no class model, ~3–5 ms) is the Pi candidate.

### Commands
```powershell
.\.venv\Scripts\python.exe scripts\download_models.py --model segmenter
# App unchanged by default; try segmentation (thread schedule) with the recommended switch interval:
.\.venv\Scripts\python.exe -m tryon.app --profile laptop --segmentation thread --gil-switch-ms 0.5
# Live debug window + measurements (stand in front of the camera, follow the on-screen prompts):
.\.venv\Scripts\python.exe scripts\evaluate_segmentation.py --modes geometry,thread --seconds 20 --show
# Repeatable comparison on a recording:
.\.venv\Scripts\python.exe scripts\compare_segmentation.py --video data\recordings\stage0_webcam_motion_20261206.mp4 --save-turned 4
```
