# 12 — Risks and fallbacks (be honest in the thesis)

| Risk | Likelihood | Mitigation / fallback |
|---|---|---|
| MediaPipe not installable on the Pi's Python | Medium | Use `uv` to install Python 3.11; else switch the `PoseTracker` implementation to ONNX Runtime with a lite pose model (MoveNet/RTMPose); interface unchanged |
| Pi OpenGL limitations break shaders | Medium | `check_gl.py` first; use GLSL ES-level code; fallback to Panda3D or CPU-light 2.5D |
| Pose too slow on Pi | Medium | Optimization ladder (docs/10); pose on every 2nd frame with prediction |
| Side/back view unstable | High at 90/180 degrees | Hysteresis, prediction, clamp; limit support to about +/-80 degrees and document |
| Camera not available | Certain right now | Phone IP camera or video files (docs/05) |
| IP camera latency feels laggy | Medium | Lower resolution/bitrate, 5 GHz Wi-Fi; or find a USB webcam |
| Procedural garments look "mannequin-like" | Medium | Good textures, correct ease, lighting match; optional imported .glb garments later |
| Phone app schema differs from assumptions | Medium | docs/SCHEMA_NOTES.md from the real repo; adapter layer only |
| Garment textures from photos are messy | High | Swatch-based patterns, color tint, front-only decals; request cutouts from the phone pipeline |
| Time overrun | Medium | Phases are ordered by value: Phase 0-4 already gives a working AR mirror; skip Phase 8 first |
| Pi overheating | Medium | Active cooler, good PSU, monitor `vcgencmd` |
| Database stores one photo per item today, the builder needs front + back | Certain until the phone app is updated | Team decision 2026-12-17: the phone app will deliver both photos. Until then, photo folders are filled by hand. `docs/14` |
| User photos the builder cannot read (dark, cut off, sleeves folded) | High | Photo rules in `docs/14` section 3; show them on the phone app's camera screen later; the mirror writes the reason to `data/wardrobe/REPORT.txt` |
| Clothes types without a template (shorts, hoodies, skirts, button-up shirts) | High | Demo with supported types (T-shirt, sweatshirt, trousers); new templates are separate work |
| Garment building on the Pi slows the live loop | Medium (unmeasured) | Low-priority separate process, build when nobody is in front; measure on the Pi. `docs/14` G4 |
| Depth-based fit exists only on Windows + Kinect | Certain | The Pi uses the colour-only fallback, which is rougher: decide between Kinect on Linux (new dependency, needs approval), improving the colour-only fit, or a laptop demo. Measure on the Pi first |
| Connecting a Pi to an account (pairing) needs backend changes | Certain | Use `.env` credentials for the thesis; pairing documented as future work. `docs/14` G7 |

Priority order if time runs short: tracking + one top and one bottom with good fit (Phases 0-4) > textures (5) > wardrobe integration (6) > Pi polish (7) > photo mode (8).
