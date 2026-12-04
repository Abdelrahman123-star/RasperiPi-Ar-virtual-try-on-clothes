# DECISIONS (short ADRs: date, decision, why, alternatives)

## D-001 Procedural 3D garments instead of 2D overlay or neural try-on
Why: side views need 3D; neural try-on cannot run live on a Pi 5 without an accelerator; developer has no 3D modeling experience.
Alternatives: 2D warp (no side view), imported meshes (needs assets and skills), neural live (too heavy).

## D-002 Camera source abstraction (webcam / IP camera / video file)
Why: no camera budget for the Pi; allows testing and benchmarking without hardware.
