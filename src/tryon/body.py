"""BodyModel (Phase 1): converts raw landmarks into the project's coordinate system.

Responsibilities: flip Y, mirror handling, smoothing (filters.OneEuroFilter), metric
measurements, calibration, yaw/facing with hysteresis, depth estimate.
See docs/06 and .agents/rules/30-geometry-conventions.md
"""
