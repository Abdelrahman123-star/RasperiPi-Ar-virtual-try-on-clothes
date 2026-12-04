# 08 — Rendering (moderngl + OpenGL ES-level features)

## Window and context
Use `glfw` to create the window and `moderngl.create_context()`. Probe the GL version with `scripts/check_gl.py` first. Keep to features available on the Pi 5 (about OpenGL 3.1 / ES 3.1). No compute, geometry or tessellation shaders.

## Camera model
Perspective projection built from `camera.fov_horizontal_deg` and the window aspect ratio so 3D garments line up with the video. Place the body root using screen position + estimated depth (docs/06). Calibrate FOV per camera and store it in `config/local.yaml`.

## Passes (every frame)
1. Background: upload the new camera frame to a texture (only when a new frame arrived); draw a fullscreen quad with depth write OFF.
2. Occluder pass: draw capsules (upper arms, forearms, thighs, shins, head sphere) with color writes OFF and depth writes ON. These make garment parts that are behind the real limbs disappear, so a raised arm correctly appears in front of the shirt.
3. Garment pass: depth test ON, alpha blend for cutouts, Lambert shading (one directional light + ambient). Ambient/brightness scaled by the average luminance of the camera frame (cheap lighting match).
4. Optional: use the person mask to discard garment fragments outside the body silhouette for tight garments (disabled for loose ones). Mask must be uploaded as a small texture.

## Skinning in the shader
Vertex shader: up to 2 bone indices/weights per vertex, bone matrices in a uniform array. Compute bone matrices on the CPU once per frame from the smoothed `BodyState`.

## Shaders (keep them tiny)
- `video.vert/frag`: fullscreen textured quad.
- `occluder.vert/frag`: position only, trivial fragment.
- `garment.vert/frag`: skinning, texture, Lambert, optional mask clipping.
Store shaders as files under `src/tryon/render/shaders/`. Use the GLSL version string validated by `check_gl.py`.

## Mirroring and left/right
The frame is flipped before inference (docs/06); rendering uses the same mirror-space coordinates. Asymmetric garments are mirrored consistently.

## Performance notes
- One VAO per garment; no per-frame buffer re-creation. Update uniforms only.
- Reuse the video texture (`texture.write(frame_bytes)`); avoid per-frame numpy conversions beyond the single BGR->RGB step.
- Use vsync with a frame limiter so the Pi does not render faster than it can display.
