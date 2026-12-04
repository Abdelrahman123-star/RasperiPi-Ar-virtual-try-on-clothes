---
description: Add a new procedural garment type (e.g. hoodie, skirt) end to end
---
1. Read docs/07_GARMENT_PIPELINE.md and .agents/rules/60-garments-assets.md.
2. Propose the parameter set for the new type (sleeve length, hem, leg width, ease, neckline, front opening) and show the plan; wait for approval.
3. Add `config/garments/<type>.yaml` and register it in the garment registry. Do NOT touch renderer code unless unavoidable (explain why).
4. Add pytest cases: vertex count within budget, no NaNs, watertight/open-boundary expectations, skin weights sum to 1, size scales with body measurements.
5. Render a test image using synthetic standing + side-turned poses and save to docs/media/<type>_front.png and docs/media/<type>_side.png.
6. Run /review-before-done.
