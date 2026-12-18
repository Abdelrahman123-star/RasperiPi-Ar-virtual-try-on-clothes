"""Download the front/back garment photos the phone app uploaded, so the mirror can build them.

A background thread asks Supabase (read-only, as the user from `.env`) for the user's own items that
have both photos, and keeps one folder per item in data/wardrobe_inputs/. It never builds anything:
`WardrobeInputWatcher` notices the folders and builds them like hand-copied photos.

Only folders recorded in the state file are ever changed or removed; hand-made folders are not touched.
Run once by hand with:  python -m tryon.wardrobe.photos
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from tryon.wardrobe.repository import SupabaseWardrobe

log = logging.getLogger(__name__)

BUCKET = "garment-photos"
GARMENT_TYPES = ("tshirt", "sweatshirt", "pants")
SIDES = ("front", "back")
DEFAULT_INTERVAL_S = 30.0


@dataclass(frozen=True)
class RemoteItem:
    id: str
    garment_type: str
    updated_at: str
    paths: dict[str, str]  # side -> object path in the bucket

    @property
    def folder_name(self) -> str:
        return f"{self.garment_type}_phone_{self.id.replace('-', '')[:12]}"


class PhotoSource(Protocol):
    def list_items(self) -> list[RemoteItem]: ...
    def download(self, path: str) -> bytes: ...


class SupabasePhotos:
    def __init__(self, repo: SupabaseWardrobe) -> None:
        self._repo = repo

    def list_items(self) -> list[RemoteItem]:
        client, user_id = self._repo.signed_in()
        rows = (
            client.table("wardrobe_items")
            .select("id,garment_type,front_photo_path,back_photo_path,updated_at")
            .eq("user_id", user_id)  # admins may read everyone's rows; the mirror shows one person's
            .execute()
            .data
            or []
        )
        items = []
        for row in rows:
            paths = {side: row.get(f"{side}_photo_path") for side in SIDES}
            kind = row.get("garment_type")
            if kind not in GARMENT_TYPES or not all(paths.values()):
                continue
            items.append(RemoteItem(str(row["id"]), kind, str(row.get("updated_at") or ""), paths))
        return items

    def download(self, path: str) -> bytes:
        client, _ = self._repo.signed_in()
        return client.storage.from_(BUCKET).download(path)


class PhotoSync:
    def __init__(self, source: PhotoSource, inputs_dir: Path, wardrobe_dir: Path, state_path: Path) -> None:
        self._source = source
        self._inputs = Path(inputs_dir)
        self._wardrobe = Path(wardrobe_dir)
        self._state_path = Path(state_path)

    def _load_state(self) -> dict[str, dict[str, str]]:
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _save_state(self, state: dict[str, dict[str, str]]) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(self._state_path)

    def sync_once(self) -> int:
        """Bring the folders in line with Supabase. Returns how many items were added, changed or removed.

        Raises if the item list cannot be fetched, so being offline never looks like "all deleted"."""
        items = {item.id: item for item in self._source.list_items()}
        state = self._load_state()
        changed = 0
        for item_id in [i for i in state if i not in items]:
            self._remove(state.pop(item_id)["folder"])
            self._save_state(state)
            changed += 1
        for item in items.values():
            known = state.get(item.id)
            folder = self._inputs / item.folder_name
            if known and known["updated_at"] == item.updated_at and folder.is_dir():
                continue
            if not known and folder.exists():
                log.warning("Not touching %s: it exists but was not downloaded by the mirror", folder)
                continue
            try:
                photos = {side: self._source.download(path) for side, path in item.paths.items()}
            except Exception as exc:  # noqa: BLE001 - one bad item must not stop the others
                log.warning("Photos of %s not downloaded, will retry: %s", item.folder_name, exc)
                continue
            if not all(data.startswith(b"\xff\xd8") for data in photos.values()):
                log.warning("Photos of %s are not JPEG files, skipped", item.folder_name)
                continue
            if known and known["folder"] != item.folder_name:  # the user corrected the garment type
                self._remove(known["folder"])
            state[item.id] = {"folder": item.folder_name, "updated_at": item.updated_at}
            self._save_state(state)  # before writing, so a half-written folder is still known as ours
            if self._write(folder, photos):
                changed += 1
                log.info("Downloaded photos from the phone: %s", item.folder_name)
        return changed

    @staticmethod
    def _write(folder: Path, photos: dict[str, bytes]) -> bool:
        folder.mkdir(parents=True, exist_ok=True)
        wrote = False
        for side, data in photos.items():
            target = folder / f"{side}.jpg"
            if target.is_file() and target.read_bytes() == data:
                continue  # e.g. only the name was edited on the phone: no rebuild needed
            tmp = folder / f"{side}.part"
            tmp.write_bytes(data)
            os.replace(tmp, target)
            wrote = True
        return wrote

    def _remove(self, folder_name: str) -> None:
        if Path(folder_name).name != folder_name or "_phone_" not in folder_name:
            log.warning("Refusing to remove unexpected folder name %r", folder_name)
            return
        for root in (self._inputs, self._wardrobe):
            shutil.rmtree(root / folder_name, ignore_errors=True)
        log.info("Removed %s (deleted or changed on the phone)", folder_name)


class PhotoSyncWorker:
    def __init__(self, sync: PhotoSync, interval_s: float = DEFAULT_INTERVAL_S) -> None:
        self._sync = sync
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="phone-photo-sync", daemon=True)
        self.status = "starting"  # read by the debug screen

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _run(self) -> None:
        was_offline = False
        while not self._stop.is_set():
            try:
                changed = self._sync.sync_once()
                self.status = f"ok, checked {time.strftime('%H:%M:%S')}" + (
                    f" ({changed} changed)" if changed else ""
                )
                was_offline = False
            except Exception as exc:  # noqa: BLE001 - offline is normal; keep the clothes we have
                self.status = (
                    f"cannot reach the phone data at {time.strftime('%H:%M:%S')}: {type(exc).__name__}"
                )
                if not was_offline:
                    log.warning("Cannot reach Supabase for phone photos, using the clothes on disk: %s", exc)
                was_offline = True
            self._stop.wait(self._interval_s)


def create_photo_sync(inputs_dir: Path, wardrobe_dir: Path, state_path: Path) -> PhotoSync | None:
    """A `PhotoSync` for the account in `.env`, or None if Supabase is not configured."""
    from tryon.wardrobe.repository import create_supabase_repository_from_env

    repo: Any = create_supabase_repository_from_env()
    if repo is None:
        return None
    return PhotoSync(SupabasePhotos(repo), inputs_dir, wardrobe_dir, state_path)


def main() -> int:
    from tryon.config import PROJECT_ROOT
    from tryon.reconstruct.pipeline import WARDROBE_DIR, WARDROBE_INPUTS_DIR

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    sync = create_photo_sync(
        WARDROBE_INPUTS_DIR, WARDROBE_DIR, PROJECT_ROOT / "data" / "cache" / "phone_photos.json"
    )
    if sync is None:
        print("Supabase is not set up: fill in .env (see .env.example).")
        return 1
    print(f"Done. {sync.sync_once()} garment(s) downloaded or updated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
