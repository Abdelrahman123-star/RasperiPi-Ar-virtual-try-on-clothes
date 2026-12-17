# 01 — Architecture

## Data flow
```
 Phone app ─► Supabase ──(background sync, read-only)──► Local cache (JSON + images)
                                                   │ front + back download (docs/14, not built yet), then the garment builder
                                                   │ one garment.glb per item
                                                   │ garment selection
                                                   ▼
Camera ─► FrameSource ─► (mirror) ─► PoseTracker ─► BodyModel ─► GarmentRig ─► Renderer ─► Display
 (thread)    latest frame   flip once  (thread)      smoothing     skinning      OpenGL      TV/window
                                      MediaPipe      metric body   matrices      + video
                                      landmarks      + yaw         per frame     background
                                      + mask
```

## Modules (src/tryon/)
| Module | Responsibility |
|---|---|
| `config.py` | Load YAML profiles (default + profile + local override) |
| `camera.py` | `FrameSource`: webcam index, IP-camera URL, or video file; latest-frame-wins capture thread |
| `pose.py` | `PoseTracker`: MediaPipe PoseLandmarker (Tasks API), returns image + world landmarks + segmentation mask |
| `filters.py` | One Euro filter for landmark smoothing |
| `body.py` | `BodyModel`: converts landmarks to the project coordinate system, metric measurements, yaw/facing, depth estimate, calibration |
| `garments/` | Procedural generator, registry, texture builder, skin weights |
| `render/` | moderngl renderer: video background, occluder proxies, garment pass, shaders |
| `wardrobe/` | `WardrobeRepository` Protocol, Supabase + local-folder implementations, cache, background sync. Turning synced items into photo garments: `docs/14_PHONE_TO_MIRROR.md` (not built yet) |
| `reconstruct/` | Photos -> rigged `garment.glb` (`python -m tryon.reconstruct`); watches `data/wardrobe_inputs/` |
| `depth_body.py`, `capture.py`, `fit_scores.py` | Body measurements from the Kinect depth (Windows only), snapshots (key S / Photo hand button), fit scores |
| `platform/` | The ONLY place for OS-specific code (Windows backends, Pi specifics) |
| `app.py` | Wires everything, owns threads, handles input (keyboard/mouse; gestures later) |

## Threads
1. Capture thread (FrameSource) — stores the newest frame.
2. Inference thread — takes newest frame, runs pose, publishes newest `BodyState`.
3. Main thread — render loop at target FPS; reads newest frame + newest `BodyState`; draws.
4. Wardrobe sync thread — slow, background, never touches the frame path.
Queues are "latest value" slots, not unbounded queues.

## Key interfaces (keep them small and stable)
```python
class FrameSource(Protocol):
    def start(self) -> None: ...
    def read(
        self,
    ) -> tuple[int, np.ndarray] | None: ...  # (frame_id, BGR frame), None if no new frame
    def stop(self) -> None: ...


class PoseTracker(Protocol):
    def process(self, frame_rgb: np.ndarray, timestamp_ms: int) -> "PoseResult | None": ...


@dataclass(frozen=True)
class BodyState:
    t: float  # seconds
    joints: np.ndarray  # (N,3) meters, project convention, smoothed
    visibility: np.ndarray  # (N,)
    yaw: float  # radians, 0 = facing camera
    facing_front: bool
    root_screen_px: tuple[float, float]
    depth_m: float
    mask: np.ndarray | None  # person segmentation mask (HxW uint8) or None


class WardrobeRepository(Protocol):
    def list_items(self) -> list["WardrobeItem"]: ...
    def get_image(self, item_id: str) -> Path: ...  # local path (cache)
```

## Rendering idea (details in docs/08)
1. Draw the camera frame as a fullscreen textured quad (depth write off).
2. Draw invisible "occluder proxies" (capsules for arms, legs, head) writing DEPTH ONLY, so garment parts behind the real arms get hidden.
3. Draw garments with depth test, simple Lambert shading scaled by the frame's average brightness.
4. Optional: clip garment overflow with the person mask where the garment should be skin-tight.

## Why not a flat 2D overlay
A flat image cannot show a side view, so it fails the main requirement. 3D garments on a tracked skeleton can.

## Why not a neural try-on in the live loop
Diffusion/VITON-style models need a large GPU and take seconds per image. The Pi 5 has no accelerator. They are only suitable for an optional offline "photo mode" (Phase 8).
