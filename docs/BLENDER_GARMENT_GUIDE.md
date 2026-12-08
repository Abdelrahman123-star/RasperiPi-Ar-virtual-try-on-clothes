# Blender garment guide — the HALO reference rig

This guide explains the exact skeleton the AR runtime uses, and how to model garments in Blender
so that they load correctly. Every number here was read from the production code
(`src/tryon/garments/skeleton.py`, `glb_loader.py`, `garment_pass.py`, `shaders/garment.vert`)
and checked against the exported rig by `scripts/blender/verify_reference_rig.py`.

> **Most important fact first:** today the runtime **ignores any skinning you author in
> Blender**. The GLB loader reads only positions, normals, UVs and triangles, then refits the
> mesh to the user's body and computes its own bone weights (section 8). So for now, the
> shape, proportions, names and pose of your mesh matter. Weight painting does not affect the
> mirror yet. The rig is still useful to model at the right pose and proportions, and to
> prepare weights for a future skin-aware loader.

## 1. Files

| File | What it is |
|---|---|
| `assets/blender/halo_reference_rig.blend` | Blender 5.2 scene: armature `HALO_Rig`, proxy body `HALO_Body_Proxy`, empty collection `Garment_Work`, a `README_HALO` text block |
| `assets/blender/halo_reference_rig.glb` | The same rig + proxy exported as glTF 2.0 with a standard skin (joints, inverse bind matrices, `JOINTS_0`/`WEIGHTS_0`) |
| `assets/blender/halo_reference_rig_spec.json` | The runtime skeleton dumped to JSON (bone heads/tails, axes, bind matrices, landmarks). Source for the Blender build |
| `scripts/blender/export_rig_spec.py` | Venv script: reads the production skeleton and writes the JSON |
| `scripts/blender/build_reference_rig.py` | Blender script: builds the `.blend` and `.glb` from the JSON |
| `scripts/blender/verify_reference_rig.py` | Venv script: checks the `.glb` against the runtime and probes the GLB loader |
| `tests/test_reference_rig.py` | Fails if the skeleton code and the committed rig drift apart |

## 2. Units and coordinate systems

All lengths are **meters**. The origin is the **hip centre** (midpoint of the two hip joints), not the
floor. With the default body the feet are about 0.91 m below the origin and the top of the head
is about 0.80 m above it.

| Space | Up | Character faces | Character's left | Notes |
|---|---|---|---|---|
| Runtime (project) | +Y | +Z (toward camera) | +X (screen right) | right-handed, `.agents/rules/30-geometry-conventions.md` |
| Blender | +Z | **−Y** (Front view, numpad 1, looks at the face) | +X | Blender (X, Y, Z) = runtime (x, −z, y) |
| glTF file | +Y | +Z | +X | the Blender exporter's default "+Y Up" maps Blender back to runtime axes 1:1 |

In Blender, keep the scene unit scale at 1.0 (meters) and keep every object's transform applied
(location 0, rotation 0, scale 1) before export.

**Mirror note:** the camera image is flipped once before pose tracking, so MediaPipe's
"LEFT" landmarks (and the `l_*` bones) follow the arm the user sees on the **right side of the screen**.
The source of this is the convention documented in `src/tryon/body.py`; it has not been checked again
on a webcam for this guide. Symmetric garments are not affected. An asymmetric detail modeled on the
character's left (+X), such as a chest logo or a pocket, will appear on the screen-right side of the
mirror image, and text reads normally (not mirrored).

## 3. Bones (exact names, runtime order)

The rig has exactly these 11 bones. **Do not rename them, and do not add or remove bones.**
The runtime refers to bones by these index numbers; the glTF file lists them in a different order
(the exporter's hierarchy order), so any tool must match bones **by name**, never by position in the list.

Rest positions are for the default body (`default_body_profile()`: shoulders 0.38 m, hips 0.30 m,
torso 0.50 m, upper arm 0.28 m, forearm 0.25 m, thigh 0.43 m, shin 0.41 m) with the default arm angle
of 17.5°. Runtime coordinates are (x, y, z) in meters.

| Index | Name | Head (runtime) | Tail (runtime) | Length | Follows MediaPipe joints |
|---|---|---|---|---|---|
| 0 | `pelvis` | (0, 0, 0) | (0, 0.25, 0) | 0.250 | hip centre → spine midpoint |
| 1 | `spine` | (0, 0.25, 0) | (0, 0.50, 0) | 0.250 | spine midpoint → shoulder centre |
| 2 | `neck` | (0, 0.50, 0) | (0, 0.68, 0.05) | 0.187 | shoulder centre → nose (11/12 → 0) |
| 3 | `l_upper_arm` | (0.19, 0.50, 0) | (0.2742, 0.2330, 0) | 0.280 | left shoulder 11 → left elbow 13 |
| 4 | `l_forearm` | (0.2742, 0.2330, 0) | (0.3494, −0.0055, 0) | 0.250 | left elbow 13 → left wrist 15 |
| 5 | `r_upper_arm` | (−0.19, 0.50, 0) | (−0.2742, 0.2330, 0) | 0.280 | right shoulder 12 → right elbow 14 |
| 6 | `r_forearm` | (−0.2742, 0.2330, 0) | (−0.3494, −0.0055, 0) | 0.250 | right elbow 14 → right wrist 16 |
| 7 | `l_thigh` | (0.15, 0, 0) | (0.165, −0.43, 0) | 0.430 | left hip 23 → left knee 25 |
| 8 | `l_shin` | (0.165, −0.43, 0) | (0.175, −0.84, 0) | 0.410 | left knee 25 → left ankle 27 |
| 9 | `r_thigh` | (−0.15, 0, 0) | (−0.165, −0.43, 0) | 0.430 | right hip 24 → right knee 26 |
| 10 | `r_shin` | (−0.165, −0.43, 0) | (−0.175, −0.84, 0) | 0.410 | right knee 26 → right ankle 28 |

There are **no hand, foot, head or finger bones.** Hands move with the forearms, feet with the shins,
and the head with `neck`. The full precision values are in `halo_reference_rig_spec.json`.

## 4. Hierarchy

**The runtime has no parent-child hierarchy.** Each frame, `compute_bone_frames()` builds all 11 bone
frames independently from the tracked joints. No bone inherits a transform from another.

To make posing in Blender natural, the reference rig adds a parent tree that follows shared joints.
**This tree exists only in Blender and the glTF file; the runtime never reads it:**

```
pelvis
├── spine
│   ├── neck
│   ├── l_upper_arm ── l_forearm
│   └── r_upper_arm ── r_forearm
├── l_thigh ── l_shin
└── r_thigh ── r_shin
```

`spine`, `neck`, the forearms and the shins are "connected" (head = parent tail). The upper arms and
thighs are not connected: they start at the shoulders and hips, not at the parent's tail.

## 5. Rest (bind) pose

- **A-pose arms:** each arm points down and out at `bind_arm_angle_deg` from vertical. The default is
  **17.5°**. Upper arm and forearm are in a straight line (no elbow bend), in the frontal plane (z = 0).
- **Legs:** slightly apart, with knees 1.5 cm and ankles 2.5 cm further out than the hips.
- **Neck:** tilted 15.5° forward, because its tail is the nose landmark (0.05 m in front of the shoulder line).
- **The arm angle is per garment.** The runtime builds a separate rig for every garment, using that
  garment's `bind_arm_angle_deg`. It comes from `config/garments/<file stem>.yaml` if that file exists;
  otherwise `infer_glb_spec()` estimates it from the sleeve geometry and clamps it to 18–82°.
  **Model the sleeves at the same angle you write in the YAML.** The included `longsleeve.glb` uses 52°.
- The loader handles sleeves differently below and above 30°: below 30° it treats them as short
  sleeves close to the body; at 30° or more it straightens long sleeves along the shoulder→wrist axis.

To get a rig at another arm angle, see section 11.

## 6. Local bone axes

For every bone, local **+Y points from head to tail** (along the bone). For the torso bones
(`pelvis`, `spine`, `neck`), local **+X points to the character's left** and local **+Z points forward**.
For the limb bones, local **+Z is the torso's forward direction** projected perpendicular to the bone,
and **+X = Y × Z**. In the rest pose, the limbs point down, so their +X points toward the character's
right.

| Bone | Local X | Local Y (along bone) | Local Z |
|---|---|---|---|
| `pelvis`, `spine` | (1, 0, 0) | (0, 1, 0) | (0, 0, 1) |
| `neck` | (1, 0, 0) | (0, 0.964, 0.268) | (0, −0.268, 0.964) |
| `l_upper_arm`, `l_forearm` | (−0.954, −0.301, 0) | (0.301, −0.954, 0) | (0, 0, 1) |
| `r_upper_arm`, `r_forearm` | (−0.954, 0.301, 0) | (−0.301, −0.954, 0) | (0, 0, 1) |
| `l_thigh` / `l_shin` | (−0.999, −0.035, 0) / (−1.000, −0.024, 0) | down the leg | (0, 0, 1) |
| `r_thigh` / `r_shin` | (−0.999, 0.035, 0) / (−1.000, 0.024, 0) | down the leg | (0, 0, 1) |

In Blender this is the normal "Y along the bone" convention with the roll set so that bone Z faces
the character's front (−Y in Blender). The build script does this with `align_roll`. Do not change the bone rolls.

## 7. Vertex weight format

**Inside the runtime** (`GarmentMesh`, uploaded by `GarmentRenderPass`):

- **2 influences per vertex:**
  - `bone_ids` is `(V, 2)` uint8, using the runtime indices 0–10 from section 3.
  - `bone_weights` is `(V, 2)` float32 and must sum to 1.
- **Vertex layout:** each vertex is packed as 13 floats: position 3, normal 3, UV 2, bone ids 2, weights 2, ambient occlusion 1.
- **Shader limits:** the shader receives `u_bones[16]` (`MAX_SHADER_BONES = 16`) and clamps ids to 0–15.

**In a glTF file** (what Blender exports, and what `halo_reference_rig.glb` contains):

- **Attributes:** `JOINTS_0` (uint8 or uint16) and `WEIGHTS_0` (float, or normalized uint8/uint16), up to 4 influences.
- **Joint indices** point into `skins[0].joints`, which is *not* runtime order (see section 3).
- **Inverse bind matrices:** one per joint, column-major MAT4.

If you paint weights for future use, keep at most **2** influences per vertex
(Weight Paint → Weights → Limit Total = 2, then Normalize All), so that no information is lost later.

## 8. How the runtime skins garments today

**At load time** (`load_glb_garment`, once, then cached in `data/cache/garments/*.npz`):

1. Read every mesh primitive: `POSITION`, `NORMAL`, `TEXCOORD_0` and `indices`. Each node's transform is
   baked into the positions. `skins`, `JOINTS_0`, `WEIGHTS_0`, inverse bind matrices, morph
   targets and animations are **not read**.
2. Guess a role for each primitive from its node path (section 10), and remove inner-lining shells
   from sleeves and collars.
3. **Refit to the user's measured body** (`_fit_parts_to_profile`):
   - Scale X, Y and Z separately so that the hem sits `hem_drop_m` below the hips and the shoulder seam
     sits 5.2 cm above the shoulder joints.
   - Match the width to the user's shoulders × chest ratio + `ease_m`.
   - Add a little fullness at the belly.
   - Straighten long sleeves along the arm.

   **The absolute size you model is therefore overwritten; your proportions and shape are kept.**
4. Merge all parts, decimate to `target_vertices` (default 12,000; hard limit 20,000), and subdivide once
   if the mesh is small (≤ 4,500 vertices, ≤ 8,500 triangles).
5. **Auto-skin** (`_auto_skin_continuous`), based on position only:
   - **Torso:** blends `pelvis` → `spine` by height.
   - **Sleeves:** blend `spine` → upper arm → forearm.
   - **Never used:** `neck`, `l_thigh`, `l_shin`, `r_thigh`, `r_shin`.
6. Bake ambient occlusion per vertex.

**Every frame** (`GarmentRig.compute_skin_matrices` + `garment.vert`):

1. **Repair hidden limbs.** Limbs with low visibility are replaced by a natural hanging pose.
2. **Build the current frames.** Each current bone frame `C_i` is built from the tracked joints. Its Y axis
   is scaled by the bone length ratio (arms 0.58–1.48, others 0.72–1.38). The torso X/Z axes are scaled
   by the shoulder-width ratio (0.80–1.25).
3. **Skin matrices:** `M_i = C_i · inverse(B_i)`, where `B_i` is the bind frame from section 5.
   These are uploaded column-major.
4. **Vertex shader:**
   - Scales the torso width by the measured chest, waist and hip shape.
   - Blends the 2 bones with **dual-quaternion skinning** (avoids the "candy-wrapper" pinching at elbows and shoulders).
   - Pushes the surface out along the normal by `normal_offset_m`.
   - Adds the small Verlet cloth-cage displacement on the torso.

## 9. Does the GLB loader support standard glTF skins?

**No.** This was checked by reading the code and by running the unmodified loader on
`halo_reference_rig.glb` (`scripts/blender/verify_reference_rig.py`, section "loader_probe"):

| glTF feature | Supported? | Evidence |
|---|---|---|
| `POSITION`, `NORMAL`, `TEXCOORD_0`, `indices` | Yes | `_extract_raw_parts` |
| Node TRS/matrix transforms | Yes, baked into positions | `_walk_mesh_nodes` |
| `skins`, `joints` | **No**, never read | — |
| `inverseBindMatrices` | **No**. The accessor reader cannot even parse `MAT4` (only SCALAR/VEC2/VEC3/VEC4) | `_TYPE_COUNTS` |
| `JOINTS_0` / `WEIGHTS_0` | **No**, never read | probe: the proxy's authored leg/neck weights do not survive; output uses only `pelvis`, `spine`, upper arms and forearms |
| Normalized integer accessors | **No**: values would be read as raw integers (affects normalized UVs/weights; Blender exports float UVs, so this is harmless today) | `_read_accessor` |
| Sparse accessors | **No** (would fail) | `_read_accessor` |
| Skinned-mesh rule "ignore the mesh node's own transform" | **No**, it is applied. Harmless when the mesh object's transform is applied (identity), as in the reference rig | `_walk_mesh_nodes` |
| Morph targets, animations | No | — |
| Draco / meshopt compression | Rejected with a clear error | `_parse_glb` |
| Materials | Only the first textured material: base colour (+factor), normal map, metallic-roughness or occlusion map. Also the old KHR spec-gloss diffuse | `_find_pbr_material_maps` |

So you can export a skinned garment safely; the skin data is simply ignored. Making the loader use
authored weights would be a production code change (remap `JOINTS_0` by bone **name** to runtime
indices, keep the top 2 influences and renormalize, and use the bind pose from the file instead of
refitting). It is not done here, as requested.

## 10. Naming rules (the loader reads names!)

The loader guesses each part's role from the **whole node path**: the names of the object and
all its parents, lower-cased. This is a substring match:

| Path contains | Role given |
|---|---|
| `rib`, `collar` or `neck` | collar (inner lining stripped) |
| otherwise `sleeve` or `arm` | sleeve (left/right chosen by the mean X of the part) |
| otherwise `front` | body front |
| otherwise `back` | body back |
| anything else | generic |

The probe confirmed these traps:

- An object under a parent named **`Armature`** gets the role *sleeve*, because "armature" contains "arm".
- An object named **`Garment`** also gets the role *sleeve*, because "garment" contains "arm".
- So do names like "warm" or "charm". This is why the rig is called `HALO_Rig`.

**Recommended names:** `body_front`, `body_back`, `sleeve_L`, `sleeve_R`, `collar`.

- If you name parts `body_front` / `body_back`, the loader measures the torso width from those parts,
  and marks the garment `calibrated` instead of `fallback-review`.
- A single-mesh garment with a neutral name (for example `Shirt`) also works. It gets the
  `fallback-review` status and the width is measured from the lower 22 % of the mesh.

## 11. Workflow in Blender

1. Open `assets/blender/halo_reference_rig.blend`. Do not edit or rename the bones.
2. Model the garment in the `Garment_Work` collection around `HALO_Body_Proxy`:
   - The front faces **−Y** (Blender front view).
   - Sleeves follow the A-pose arm angle you will set in the YAML.
   - Leave a few centimetres of ease over the proxy.
   - Keep the mesh single-layer if you can.
3. Name the objects as in section 10. Apply all transforms (Ctrl+A → All Transforms).
4. Optional, for checking only: add an Armature modifier pointing to `HALO_Rig` and transfer weights
   from the proxy (Data Transfer modifier → Vertex Data → Vertex Groups, "Nearest Face Interpolated").
   Then limit to 2 influences and normalize. Pose the rig to see how the garment would deform.
   **Remember: the current runtime ignores these weights.**
5. Export: File → Export → glTF 2.0 (`.glb`), with these settings:
   - **Limit to Selected Objects**, with only the garment meshes selected. **Never export the proxy body**:
     the loader merges every mesh in the file into one garment.
   - **+Y Up on**, **Apply Modifiers on**.
   - **No Draco or meshopt compression.**
   - **One textured material.** Images packed in the file, ≤ 1024 px (larger images are downscaled).
   - Under ~20k vertices is fine; the loader decimates to `target_vertices`.
6. Put the `.glb` in `assets/garments/`. Every `.glb` there is picked up automatically as a **top**.
7. Add `config/garments/<same stem>.yaml` with at least `name`, `garment_type` (`tshirt`, `longsleeve`
   or `jacket`), `layer`, `ease_m`, `hem_drop_m` and **`bind_arm_angle_deg`**. Copy `config/garments/longsleeve.yaml` as a starting point.
8. Record the asset and its license in `assets/LICENSES.md`.

**Bottoms (pants, shorts, skirts) cannot be loaded from GLB today.** `infer_glb_spec` only produces tops,
and the GLB fitting and auto-skinning never use the leg bones. Pants and shorts come from the
procedural generator.

### Regenerating the rig

Rebuild the rig after any change to `skeleton.py`, or to get another arm angle:

```bash
python scripts/blender/export_rig_spec.py --arm-angle 17.5
"C:/Program Files/Blender Foundation/Blender 5.2/blender.exe" --background --factory-startup \
  --python scripts/blender/build_reference_rig.py -- \
  --spec assets/blender/halo_reference_rig_spec.json --out-dir assets/blender
python scripts/blender/verify_reference_rig.py
pytest -q tests/test_reference_rig.py
```

For a 52° long-sleeve rig, export the spec with `--arm-angle 52 --out <other>.json`, then build with
`--name halo_reference_rig_a52`. Keep the default 17.5° files as the committed reference, because
`tests/test_reference_rig.py` checks them.

## 12. Verified vs not verified

**Verified (2026-12-08, Blender 5.2.3 LTS, `verify_reference_rig.py` → PASS):**

- The 11 joint names match `BONE_NAMES`.
- **Joint heads:** within 0.0005 mm of the runtime bind frames.
- **Local axes:** within 0.011° (float32 rounding in Blender).
- **Inverse bind matrices:** equal to the inverse of the runtime bind frames to within 1.2e-6.
- **Proxy body:** 4,294 vertices, ≤ 2 influences, weights sum to 1, all 11 bones used.
- **Visual check:** front and side renders show the proxy aligned to the bones and facing Blender −Y.

**Not verified:**

- No Blender-made garment has been loaded in the live app yet.
- The mirror-side note in section 2 has not been re-checked on a webcam.
- The proxy body is a simple capsule mannequin for scale and pose reference. It is not an accurate human body.
