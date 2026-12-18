# Third-party assets and models (record EVERY asset here)

| Asset | Source URL | License | Used for |
|---|---|---|---|
| MediaPipe pose_landmarker_lite.task | https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker | Apache-2.0 (verify on the page) | Pose tracking |
| MediaPipe selfie_multiclass_256x256.tflite (float32, SHA-256 c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0) | https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite (model card: https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Multiclass) | Apache-2.0 (verified 2026-12-08 on the model card, quoting Google's model-card PDF). Out of scope per card: surveillance/identity recognition, pixel-perfect masks | Optional body-part segmentation hints (phase 7a Stage 1); not committed (`models/*.tflite` is gitignored) |
