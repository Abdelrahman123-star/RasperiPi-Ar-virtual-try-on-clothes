# 14 — From the phone app to the mirror (end to end)

Updated 2026-12-17 after the team decision: **the phone app delivers a front photo and a back photo of each garment.**
Current focus: the Raspberry Pi side (two photos -> AR try-on). The phone-app side is implemented later. Nothing here changes the phone-app repo.

## 1. How it will work
1. The user photographs a garment in the phone app (React Native), **front and back**.
2. The phone app sends both photos to Supabase, together with what its recognition gives: clothes type (DeepFashion2 API), pattern and other attributes (Fashion-CLIP).
3. The Raspberry Pi, signed in to the same account, downloads the two photos.
4. The Pi turns the two photos into a 3D garment (once per garment).
5. The mirror shows the garment on the user (AR try-on).

```
 PHONE APP (later)              SUPABASE (later)            RASPBERRY PI / MIRROR (this repo, current focus)
 front + back photo   ──►  2 photos + type, pattern   ──►  download (NOT BUILT)
 DeepFashion2, Fashion-CLIP    for this account                  │
                                                                 ▼
                                                  data/wardrobe_inputs/<type>_<id>/front.jpg + back.jpg
                                                                 │  builder (BUILT)
                                                                 ▼
                                                  data/wardrobe/<type>_<id>/garment.glb
                                                                 │  mirror app (BUILT)
                                                                 ▼
                                                              AR try-on
```

The hand-over point is the folder with `front.jpg` + `back.jpg`. Today the folder is filled by hand; later the Pi fills it from the database. Everything below that line stays the same.

## 2. What works today
| Part | State |
|---|---|
| Two photos -> 3D garment | **Built.** `tshirt`, `sweatshirt`, trousers (`jeans` / `pants` in the folder name). `jacket` and `dress` templates exist but were not re-tested in the check below. |
| New folder picked up automatically | **Built.** The mirror builds new or changed folders at startup and while running. About 10 s per garment on the laptop. |
| AR try-on of the result | **Built** on Windows (Kinect or webcam). |
| Reading items from Supabase | **Built, read-only**, but for the phone app's current schema: one cropped photo per item. |
| Downloading front + back into the input folders | **Not built.** Needs the database to store both photos first. |
| Running on the Raspberry Pi | **Not tested.** |

### Check of the main flow (2026-12-17, laptop)
Front + back pairs built from scratch as new folders, previews inspected.

| Case | Result |
|---|---|
| Blue, pink, black T-shirt | works |
| Sweatshirt (long sleeves) | works |
| Trousers; same photos in a folder named `sweatpants_*` | works (no real pair of sweatpants was tested) |
| PNG files; smaller photos; photos taken sideways | works |
| Same T-shirt photos at 55 % brightness (dark room) | **fails** the shape check |
| Files named `IMG_1.jpg`, `IMG_2.jpg` | **fails**: files must have `front` and `back` in their names |
| Only a front photo | **fails**: both photos are required |
| Folder `shorts_*`, folder `hoodie_*` | **fails**: no template for these types yet |

These variations come from a small set of real garments. They show the flow works; they are not a success rate for all clothes.

## 3. Rules for the photos (for the user now, for the phone app's camera screen later)
- Two photos of the same garment: front and back.
- Garment laid flat and whole in the picture, on a surface of a different colour.
- Sleeves spread away from the body.
- Good light.
- At least 400 px on the short side.

## 4. What the phone app / database will need to provide (later)
- The **original front photo and back photo** as two separate images, marked which is which. The current schema has one `crop_base64` per item (`docs/SCHEMA_NOTES.md`); how to store two is to be designed with the team. Do not invent columns here.
- The **clothes type**, so the Pi picks the right template (mapping in `docs/SCHEMA_NOTES.md`).
- A stable **item id** and `updated_at`, so the Pi knows what is new or changed.
- Pattern and other attributes are optional: the 3D garment takes its look from the photos.

## 5. Later work on the Pi (Phase 6b, not started)
1. Download front + back for new items into `data/wardrobe_inputs/<type>_<id>/`.
2. Hide items that were deleted in the phone app.
3. Check for new items about every 60 s (today: 300 s).
4. Measure the build time on the Pi; build at low priority so the live mirror stays smooth. If it is too slow, the same build can move to the phone app's Python backend and the Pi downloads the `.glb`.
5. Signing in: `.env` email + password on the Pi for the thesis; pairing with a code from the phone app is future work (needs database writes).

## 6. Security and privacy (unchanged, see `.agents/rules/40-security-privacy-supabase.md`)
- Read-only, anon key + the user's own sign-in, never the `service_role` key. Row Level Security returns only the signed-in user's items.
- Secrets only in `.env`. Never in git, logs or screenshots.
- Camera pictures and body measurements never leave the device.
