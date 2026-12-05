"""Background wardrobe sync thread with instant offline cache startup (Phase 6)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from tryon.wardrobe.models import WardrobeItem
from tryon.wardrobe.repository import LocalFolderWardrobe, WardrobeRepository

log = logging.getLogger(__name__)


class WardrobeSyncWorker:
    """Loads cached wardrobe immediately and syncs from remote on a background thread.

    Never blocks the render loop; network or auth failures are logged once per sync interval
    and set `status = "offline"`.
    """

    def __init__(
        self,
        cache_dir: Path,
        remote: WardrobeRepository | None = None,
        sync_interval_s: float = 300.0,
    ) -> None:
        self._cache_dir = cache_dir
        self._images_dir = cache_dir / "images"
        self._local = LocalFolderWardrobe(cache_dir)
        self._remote = remote
        self._sync_interval_s = max(float(sync_interval_s), 5.0)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        cached = self._local.fetch_items(self._images_dir)
        self._items: list[WardrobeItem] = cached
        self._version: int = 1 if cached else 0
        self._status: str = "offline (cached)" if remote is None else "syncing"
        if cached:
            log.info("Loaded %d wardrobe items from local cache (%s)", len(cached), cache_dir)

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    def snapshot(self) -> tuple[list[WardrobeItem], int, str]:
        """Thread-safe non-blocking read returning `(items, version, status)`."""
        with self._lock:
            return list(self._items), self._version, self._status

    def sync_once(self) -> bool:
        """Run one remote sync pass (safe to call from tests or background thread)."""
        if self._remote is None:
            with self._lock:
                self._status = "offline (cached)"
            return False
        with self._lock:
            known = {item.id: item.updated_at for item in self._items}
        try:
            fresh = self._remote.fetch_items(self._images_dir, known_updated=known)
            self._local.save_items(fresh)
            changed = [(it.id, it.updated_at) for it in fresh] != [(k, v) for k, v in known.items()]
            with self._lock:
                self._items = fresh
                if changed or self._version == 0:
                    self._version += 1
                self._status = f"online ({len(fresh)})"
            log.info("Synced %d wardrobe items from Supabase", len(fresh))
            return True
        except Exception as exc:
            log.warning("Wardrobe sync failed (continuing offline with cache): %s", exc)
            with self._lock:
                self._status = f"offline ({len(self._items)} cached)"
            return False

    def start(self) -> None:
        if self._remote is None or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="wardrobe-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sync_once()
            self._stop.wait(self._sync_interval_s)

