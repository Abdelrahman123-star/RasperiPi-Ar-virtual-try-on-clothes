"""Read-only WardrobeRepository implementations (LocalFolderWardrobe + SupabaseWardrobe).

Security rules (AGENTS.md & docs/09_SUPABASE_INTEGRATION.md):
- Strictly READ-ONLY (SELECT only on `public.wardrobe_items`).
- NEVER use the service_role key; use SUPABASE_URL + SUPABASE_ANON_KEY + owner email/password.
- Secrets live only in `.env` (gitignored) and are never logged or printed.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from tryon.config import PROJECT_ROOT

log = logging.getLogger(__name__)


class SupabaseWardrobe:
    """Read-only Supabase repository for `public.wardrobe_items` using anon key + user auth."""

    def __init__(self, url: str, anon_key: str, email: str, password: str) -> None:
        self._url = url
        self._anon_key = anon_key
        self._email = email
        self._password = password
        self._client: Any = None
        self._signed_in = False

    def _ensure_client(self) -> Any:
        if self._client is None:
            from supabase import create_client

            self._client = create_client(self._url, self._anon_key)
        if not self._signed_in:
            self._client.auth.sign_in_with_password({"email": self._email, "password": self._password})
            self._signed_in = True
        return self._client

    def signed_in(self) -> tuple[Any, str]:
        """The authenticated client and the id of the signed-in user."""
        client = self._ensure_client()
        session = client.auth.get_session()
        if session is None:
            self._signed_in = False
            raise RuntimeError("Supabase session is gone; signing in again on the next try")
        return client, str(session.user.id)


def create_supabase_repository_from_env(env_path: Path | None = None) -> SupabaseWardrobe | None:
    """Build a `SupabaseWardrobe` from `.env` credentials, or return None if not configured."""
    target = env_path or (PROJECT_ROOT / ".env")
    if target.exists():
        load_dotenv(target, override=False)

    url = (os.getenv("SUPABASE_URL") or os.getenv("NEXT_PUBLIC_SUPABASE_URL") or "").strip()
    anon_key = (os.getenv("SUPABASE_ANON_KEY") or os.getenv("NEXT_PUBLIC_SUPABASE_ANON_KEY") or "").strip()
    email = (os.getenv("SUPABASE_EMAIL") or "").strip()
    password = (os.getenv("SUPABASE_PASSWORD") or "").strip()

    if not (url and anon_key and email and password):
        log.info("Supabase credentials incomplete in .env; running in offline/local wardrobe mode")
        return None
    if "service_role" in anon_key.lower():
        raise ValueError("Refusing to use service_role key — use SUPABASE_ANON_KEY only")
    return SupabaseWardrobe(url=url, anon_key=anon_key, email=email, password=password)
