# SCHEMA_NOTES (inspected read-only from phone-app repo on 2026-12-05)

- **Phone-app repo path (read-only):** `C:\Users\HP\Desktop\GradProject Code`
  - Inspected files: `supabase/migrations/0002_wardrobe.sql`, `services/api/app/ai/garment/{schemas.py,classifier.py,postprocess.py,pipeline.py}`.
- **Supabase tables / columns / types:**
  - `public.wardrobe_items`:
    - `id` (`uuid`, primary key)
    - `user_id` (`uuid`, not null, references `auth.users(id)`)
    - `name` (`text`, not null, default `'Garment'`)
    - `category` (`text`, not null)
    - `confidence` (`double precision`, nullable)
    - `crop_base64` (`text`, nullable — base64 data URI `data:image/jpeg;base64,...`)
    - `colors` (`jsonb`, not null, default `'[]'` — list of `{"color_name": str, "hex": str, "rgb": [r,g,b], "percentage": float}`)
    - `attributes` (`jsonb`, not null, default `'{}'` — `{"fabric": AttributeGroup, "pattern": AttributeGroup, "subtype": AttributeGroup}` where each `AttributeGroup` has `{"predicted": str|null, "confidence": float|null, "top_candidates": [...]}`)
    - `created_at` (`timestamptz`, not null)
    - `updated_at` (`timestamptz`, not null, auto-updated by trigger)
- **Storage buckets and path patterns:**
  - None required for `wardrobe_items`! Each item's cleaned garment cutout is stored inline in `crop_base64` as a base64 JPEG data URI.
- **RLS policies relevant to reading the wardrobe:**
  - RLS enabled on `public.wardrobe_items`.
  - Policy `"wardrobe_items_select_own"`: `for select to authenticated using (user_id = auth.uid())`.
  - Auth flow: sign in with `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_EMAIL`, `SUPABASE_PASSWORD` from `.env` (gitignored, never `service_role` key).
- **Category values returned by the recognition API (Roboflow `deepfashion2-m-10k/2` + subtypes):**
  - DeepFashion2 broad classes: `short_sleeved_shirt`, `long_sleeved_shirt`, `short_sleeved_outwear`, `long_sleeved_outwear`, `vest`, `sling`, `shorts`, `trousers`, `skirt`, `short_sleeved_dress`, `long_sleeved_dress`, `vest_dress`, `sling_dress` (plus `shirt`, `outwear`, `dress`, `unknown`).
  - Fashion-CLIP `attributes.subtype.predicted`:
    - `outwear`: `bomber jacket`, `trench coat`, `denim jacket`, `puffer jacket`, `leather jacket`, `tailored blazer`, `cardigan`, `windbreaker`
    - `shorts`: `casual cotton shorts`, `chino shorts`, `denim shorts`, `linen shorts`, `athletic running shorts`, `tailored high-waist shorts`
    - `trousers`: `straight-leg denim jeans`, `skinny jeans`, `cargo pants`, `tailored trousers chinos`, `sweatpants joggers`, `wide-leg trousers`
    - `shirt`: `ribbed short-sleeve top`, `crewneck t-shirt`, `button-up shirt blouse`, `polo shirt`, `knit sweater`, `tank top`, `hoodie sweatshirt`
    - `dress`: `casual summer sundress`, `slip dress`, `cocktail dress`, `maxi dress`
- **Pattern values (`attributes.pattern.predicted`):**
  - `solid plain`, `plaid tartan`, `striped pattern`, `floral print`, `graphic logo print`, `camouflage pattern`, `polka dot`
- **Does a background-removed cutout already exist? Where?**
  - **Yes!** `crop_base64` is already polygon-cropped, hanger-cleaned, deskewed, and centered on a clean white (`#FFFFFF`) background JPEG (`postprocess_garment_crop` in `services/api/app/ai/garment/postprocess.py`). Our Phase 5 `extract_foreground_mask()` segments directly from the white background to extract clean swatches and front decals!

## Added 2026-12-15 (from the local cache and the builder, no new schema read)
- Mapping from the recognition categories to the garment builder (`SUPPORTED_CATEGORIES`: tshirt, sweatshirt, jeans, jacket, dress; updated 2026-12-17):

| Phone-app category | Builder type | Today |
|---|---|---|
| `short_sleeved_shirt` | tshirt | yes |
| `trousers` | jeans | yes |
| `long_sleeved_dress`, `short_sleeved_dress`, `vest_dress`, `sling_dress`, `dress` | dress | yes (check each) |
| `long_sleeved_outwear`, `short_sleeved_outwear`, `outwear` | jacket | yes (check each) |
| `long_sleeved_shirt` | sweatshirt when it is a closed pull-over (check the Fashion-CLIP subtype) | yes for sweatshirts, no for button-up shirts |
| `shirt`, `shorts`, `skirt`, `vest`, `sling` | none | no template yet |

- The cached items are single crops from the old flow (184x248 to 823x841). The team decided on front + back photos for the mirror (docs/14); the columns for that do not exist yet.
- Re-read the phone-app repo before building the bridge: this file was written from the repo as of 2026-12-05.
