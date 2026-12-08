"""Outfits of photo-reconstructed (HALO) garments for the G key in the mirror.

An outfit is a named list of item folders under data/wardrobe/, worn together (e.g. a T-shirt
with jeans). The list lives in data/wardrobe/outfits.json (git-ignored, next to the items):

    [
      {"name": "casual", "items": ["tshirt_001", "jeans_001"]},
      {"name": "evening", "items": ["dress_011"]}
    ]

Without that file every usable item is its own outfit. Items that are missing, failed validation
or have a garment type the app cannot wear yet are skipped with a warning, so one bad item never
stops the mirror. Only metadata.json is read here (cheap); the GLB is loaded when the outfit is
shown (lazy, outside the per-frame path).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from tryon.garments.halo_loader import SUPPORTED_CATEGORIES, read_item_status
from tryon.reconstruct.pipeline import ReconstructionError, category_from_name

log = logging.getLogger(__name__)

OUTFITS_FILENAME = "outfits.json"
_SLOT = {"tshirt": "top", "jeans": "bottom"}  # one garment per slot is worn


@dataclass(frozen=True)
class HaloOutfit:
    name: str
    items: tuple[Path, ...]


def usable_item(item_dir: Path) -> tuple[str | None, str]:
    """(category, "") when the item can be worn, else (None, reason)."""
    if not (item_dir / "garment.glb").is_file():
        try:
            category_from_name(item_dir.name)  # dress_*, jacket_*: cannot be built at all yet
        except ReconstructionError as exc:
            return None, str(exc)
        return None, "not built yet (run: python -m tryon.reconstruct --all)"
    meta = read_item_status(item_dir)
    category = meta.get("category")
    if category not in SUPPORTED_CATEGORIES:
        return None, f"garment type {category!r} is not supported yet"
    if meta.get("status") != "valid":
        return None, f"status is {meta.get('status')!r} (see {item_dir / 'metadata.json'})"
    return str(category), ""


def _usable_items(names: list[str], wardrobe_dir: Path, outfit: str) -> tuple[Path, ...]:
    kept: list[Path] = []
    slots: dict[str, str] = {}
    for name in names:
        item_dir = wardrobe_dir / name
        category, reason = usable_item(item_dir)
        if category is None:
            log.warning("Outfit %r: skipping %s: %s", outfit, name, reason)
            continue
        slot = _SLOT[category]
        if slot in slots:
            log.warning(
                "Outfit %r: %s and %s are both a %s; wearing %s", outfit, slots[slot], name, slot, name
            )
            kept = [p for p in kept if p.name != slots[slot]]
        slots[slot] = name
        kept.append(item_dir)
    return tuple(kept)


def load_halo_outfits(wardrobe_dir: Path, outfits_file: Path | None = None) -> list[HaloOutfit]:
    """Outfits from outfits_file (default <wardrobe_dir>/outfits.json) or one per usable item.

    Raises ValueError when the file exists but is not a list of {"name", "items"} objects."""
    wardrobe_dir = Path(wardrobe_dir)
    path = Path(outfits_file) if outfits_file is not None else wardrobe_dir / OUTFITS_FILENAME
    outfits: list[HaloOutfit] = []
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: not valid JSON ({exc})") from exc
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a list of outfits")
        for i, entry in enumerate(data):
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("items"), list)
                or not all(isinstance(n, str) for n in entry["items"])
            ):
                raise ValueError(f'{path}: outfit {i + 1} needs "items": ["item_folder", ...]')
            name = str(entry.get("name") or f"outfit {i + 1}")
            items = _usable_items(entry["items"], wardrobe_dir, name)
            if items:
                outfits.append(HaloOutfit(name, items))
            else:
                log.warning("Outfit %r has no wearable items; skipped", name)
    elif outfits_file is not None:
        raise ValueError(f"outfits file not found: {path}")
    elif wardrobe_dir.is_dir():
        for item_dir in sorted(p for p in wardrobe_dir.iterdir() if p.is_dir()):
            items = _usable_items([item_dir.name], wardrobe_dir, item_dir.name)
            if items:
                outfits.append(HaloOutfit(item_dir.name, items))
    return outfits
