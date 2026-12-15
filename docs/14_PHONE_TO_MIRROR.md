# 14 — From the phone app to the mirror (end to end)

Status: **design, not built.** Written 2026-12-15 after reading the code and testing one phone-app photo.
Decisions that need the user are in section 5. Nothing here changes the phone-app repo.

## 1. The goal
You photograph a garment with the phone app (React Native). The app's cloud API recognises it
(Roboflow DeepFashion2 for the category, Fashion-CLIP for subtype, fabric, pattern) and the item is saved
in your Supabase account. The Raspberry Pi mirror, signed in to **the same account**, shows those clothes on
your body. No keyboard, no cloud AI in the live loop.

```
 PHONE APP (other repo)                          SUPABASE                     RASPBERRY PI MIRROR (this repo)
 photo ─► recognition API ─► cleaned crop ─►  public.wardrobe_items  ─►  sync thread (read-only, background)
          (category, colours,   (one JPEG,       (RLS: own rows only)        │ cache: data/cache/items.json + images
           pattern, subtype)     white bg)                                   ▼
                                                                  bridge (NOT BUILT): crop -> data/wardrobe_inputs/<type>_<id>/
                                                                             │ builder (exists): python -m tryon.reconstruct
                                                                             ▼
                                                                  data/wardrobe/<id>/garment.glb ─► renderer ─► TV
```

## 2. What exists today (checked in the code, 2026-12-15)
| Part | State |
|---|---|
| Sync from Supabase | **Built.** `wardrobe/sync.py` + `SupabaseWardrobe`: read-only `select` on `wardrobe_items`, anon key + the owner's email and password from `.env`, every `wardrobe.sync_interval_s` (300 s), cache in `data/cache/`, works offline from the cache. |
| Garment builder from photos | **Built.** `python -m tryon.reconstruct`: two flat-lay photos (`front.jpg`, `back.jpg`) -> `data/wardrobe/<id>/garment.glb`. Watches `data/wardrobe_inputs/`. 10-20 s per garment on the laptop. |
| Link between the two | **Missing.** The synced phone-app items are downloaded but never turned into photo garments. The mirror's photo garments come only from the local folder `data/wardrobe_inputs/`. |
| Connecting the Pi to an account | Only `.env` credentials (one account per Pi). No pairing step. |
| Pi tested | **No.** No Pi number exists for sync, building or drawing. |

Your local cache (13 items from the phone app, 2026-12-15) shows what the phone app really delivers:
- One cleaned crop per item (white background, front view), not a front and a back photo.
- Categories seen: `short_sleeved_shirt` (5), `long_sleeved_shirt` (3), `long_sleeved_dress` (2), `trousers`, `shorts`,
  `long_sleeved_outwear`.
- Crop sizes vary a lot: **5 of the 13 are under 400 px on the short side**, which the builder refuses.

## 3. Gaps and options
| # | Gap | Options | Recommendation |
|---|---|---|---|
| G1 | **One photo from the phone, two needed by the builder.** Test (2026-12-15): one `short_sleeved_shirt` crop used as front and back built a valid shirt in 4.3 s. Flaws: the back shows the front print ("same image" warning); a 226x321 trousers crop was refused. | A. Phone app also stores a back photo (change in the OTHER repo, propose only). B. "Single photo" mode in this repo: front from the crop, plain back in the garment colour. C. Keep photos by hand in `data/wardrobe_inputs/`. | **B first** (no phone change, works today), **A later** if the thesis wants better backs. Build B only after the user approves. |
| G2 | **Small crops.** 5 of 13 are under 400 px. | Phone app saves a larger crop (other repo) / builder accepts smaller photos at lower quality / those items are marked "not wearable". | Mark "not wearable" with the reason, and ask the phone app for >= 600 px crops. |
| G3 | **Category coverage.** The builder makes `tshirt`, `jeans`, `jacket`, `dress`. | Map `short_sleeved_shirt` -> tshirt, `trousers` -> jeans, `*_dress` -> dress, `*_outwear` -> jacket. `long_sleeved_shirt`, `shorts`, `skirt`, `vest`, `sling` have no template yet. | Map what exists; show the rest as "not available yet". In the cache: 9 of 13 have a template, but 4 of those 9 are too small, so **5 of 13 are wearable today**. |
| G4 | **Building on the Pi.** 10-20 s on the laptop; Pi time unknown, and it competes with the live loop for the CPU. | Build in a separate low-priority process / only when nobody is in front of the mirror / build on the phone side or a server and sync the `.glb` (other repo). | Separate low-priority process, built when idle. **Measure on the Pi first.** |
| G5 | **Freshness.** New phone items show up after up to 5 minutes. | Poll every 30-60 s / Supabase Realtime. | Poll every 60 s for the Pi profile; Realtime is optional later. |
| G6 | **Removed items.** An item deleted in the phone app stays in the cache. | Compare ids at each sync; hide what is gone (never delete files without asking). | Hide on sync. |
| G7 | **Connecting a Pi to an account.** | 1. `.env` email + password on the Pi (works now). 2. Pairing: the mirror shows a short code, you approve it in the phone app. Needs a new table or function in Supabase and a screen in the phone app (other repo, and a **write**, which the brief excludes today). | **1 for the thesis.** Document 2 as the product version. |
| G9 | **Where does photo -> 3D garment run?** The builder is Python (numpy, OpenCV, Pillow only; ~10-20 s on the laptop). The garment file is built once per garment; it is fitted to each wearer when it is loaded (about 0.2 s). | A. On the phone (React Native): needs a full rewrite in another language, not realistic. B. On the phone app's Python backend (`services/api`, which already runs the recognition), result stored in Supabase Storage, Pi only downloads a small `.glb`: fastest for the user, light for the Pi, but changes the OTHER repo (backend, storage, a write) and needs approval. C. On the Pi: no change to the phone app, works offline, but uses the Pi CPU and its time is unmeasured. | **C first** for the thesis (nothing to change elsewhere; keep the build in a separate low-priority process), designed so the step can move to **B** later: the `.glb` file is the hand-over format, so the Pi code does not change. Decide after measuring the build time on the Pi. |
| G8 | **No status back to the phone.** The phone app cannot see "this item is wearable / failed because...". | Needs a write to Supabase. Out of scope today. | Show it on the mirror and in `data/wardrobe/REPORT.txt` only. |

## 4. Proposed build (Phase 6b), small steps, each with a test
1. `wardrobe/bridge.py`: for each synced item with a mapped category, write `data/wardrobe_inputs/<type>_<id>/front.jpg` (the crop) and a marker saying "single photo". Skip items that are too small and record why. Test with the real cache and a fake repository.
2. Single-photo mode in `reconstruct/pipeline.py`: plain back in the garment colour, no "same image" warning, crop quality checks. Test: shirt from one crop, measure the build time.
3. Mirror: hide items removed in the phone app; show "building..." and "not available: <reason>" (the mirror already shows build messages).
4. Pi profile: `sync_interval_s: 60`, builder at low priority. Measure on the Pi.
5. Optional: pairing (G7-2) and a back photo from the phone app (G1-A), only after the user decides to change the phone-app repo.
Definition of done: take a photo of a new garment in the phone app and see it on the mirror within 2 minutes without touching the Pi; the mirror still starts offline from the cache.

## 5. Decisions needed from the user
1. Do you accept **single-photo mode** (back in the plain garment colour) as the default, with a back photo from the phone app as a later upgrade?
2. Is it acceptable for the Pi to **sign in with your email and password in `.env`** (one account), with pairing left as future work?
3. May the phone-app repo change (larger crops, optional back photo, pairing)? Until you say yes, this repo only reads.
4. Which wardrobe items must be wearable for the demo? (Today: short-sleeved shirts, trousers, dresses, outerwear.)

## 6. Security and privacy (unchanged rules, see `.agents/rules/40-security-privacy-supabase.md`)
- Read-only, anon key + the user's own sign-in, never the `service_role` key. Row Level Security returns only the signed-in user's items.
- Secrets only in `.env` on the Pi. Never in git, logs or screenshots.
- Camera pictures and body measurements never leave the device. Wardrobe photos come from the user's own account and are cached on the Pi in `data/cache/` (git-ignored).
- The Pi must not forward wardrobe photos to any other service.

## 7. Not checked yet
- The phone-app schema was read on 2026-12-05 (`docs/SCHEMA_NOTES.md`); re-check it before building the bridge.
- Nothing here was run on a Raspberry Pi.
- The single-photo result was judged on the preview picture only, not on a person.
