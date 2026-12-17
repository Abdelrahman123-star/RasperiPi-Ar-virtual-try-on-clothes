# 09 — Supabase integration (read-only)

1. Do NOT guess the schema. Inspect the phone-app repo (read-only) for migrations, generated types, storage bucket names, and RLS policies. Write what you find to `docs/SCHEMA_NOTES.md` (tables, columns, types, storage paths, categories list). If unavailable, ask the user.
2. Auth: `supabase-py` with `SUPABASE_URL` + `SUPABASE_ANON_KEY`; sign in with the owner's email/password from `.env` so RLS returns only that user's wardrobe. Never use the service_role key.
3. Repository pattern: `WardrobeRepository` Protocol with `SupabaseWardrobe` and `LocalFolderWardrobe` (folder of images + `items.json`) for offline development and tests.
4. Sync: background thread, every `wardrobe.sync_interval_s`, compares `updated_at`, downloads new/changed images to `data/cache/images/`, writes `data/cache/items.json`. The app starts from the cache and keeps working offline.
5. Item model (adapt to real schema): `id`, `category`, `dominant_color`, `pattern`, `image_path`, `cutout_path | None`, `updated_at`.
6. Failure handling: network errors are logged once per interval and never reach the render loop. Show a small "offline" indicator, nothing more.
7. Optional improvement to agree with the user first: ask the phone app pipeline to also store a background-removed cutout PNG. That is a change in the OTHER repo, so the agent must only propose it, never do it.

## Update 2026-12-17: what is built and what is planned
- Built and read-only: sign-in with `.env`, `select` on `wardrobe_items`, cache in `data/cache/`, background sync (`wardrobe/sync.py`). This reads the current schema (one cropped photo per item).
- Team decision: the phone app will store a **front and a back photo** per garment, plus the recognised type and attributes. Implemented later.
- After that, the Pi downloads the two photos into `data/wardrobe_inputs/<type>_<id>/` and the existing builder does the rest. Flow and requirements: `docs/14_PHONE_TO_MIRROR.md`.
- Anything that writes to Supabase or changes the phone-app repo needs the user's approval first.
