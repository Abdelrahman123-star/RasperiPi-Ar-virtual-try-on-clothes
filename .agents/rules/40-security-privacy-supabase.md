# Security, privacy, Supabase
- Use `supabase-py` with the ANON key and sign in as the wardrobe owner (Row Level Security applies). NEVER use or request the `service_role` key.
- Access is READ-ONLY: only `select` and storage downloads. No insert/update/delete from this project.
- Secrets only via `.env` (python-dotenv). `.env` is gitignored; `.env.example` has placeholders only. Never print, log, or commit secrets. If you see one in a file, stop and tell the user.
- Before writing wardrobe code: inspect the phone-app repo (read-only) for the real table names, columns, storage buckets and RLS policies, and write them to docs/SCHEMA_NOTES.md. If the repo is not available, ASK the user for the schema.
- Wardrobe code goes behind `WardrobeRepository` (Protocol) with two implementations: `SupabaseWardrobe` and `LocalFolderWardrobe` (for offline dev/tests). The live loop only ever talks to the local cache.
- Sync runs in a background thread; downloaded images are cached under `data/cache/` with ETag/updated_at checks. App must start and work with no internet if the cache exists.
- Camera frames and body measurements stay on the device. Nothing from the camera is uploaded. Recordings only via the explicit `scripts/record_session.py`, saved under `data/recordings/` (gitignored).
- Licenses: every third-party asset (model, texture, mesh) must be recorded in assets/LICENSES.md with source URL and license. No asset without a license that permits use in a university project.

- Phone app -> mirror flow, pairing and the open decisions: `docs/14_PHONE_TO_MIRROR.md`. Pairing, status messages back to the phone, or any other write to Supabase / change in the phone-app repo is an exception to the read-only rule and needs the user's explicit approval first.
