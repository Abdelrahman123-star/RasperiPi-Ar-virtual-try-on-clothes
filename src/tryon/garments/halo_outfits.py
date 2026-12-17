"""Outfits of photo-reconstructed (HALO) garments for the mirror (G = next outfit, 2 = next bottom).

Automatic rules (default): every top (T-shirt, sweatshirt, jacket) is worn on the current bottom (jeans), a
dress is worn alone, and with no tops or dresses the bottom is shown alone. Key 2 changes the
bottom under the tops.

Hand-made outfits (optional) override the rules: data/wardrobe/outfits.json (git-ignored, next to
the items) is a list of named item-folder lists:

    [
      {"name": "casual", "items": ["tshirt_001", "jeans_001"]},
      {"name": "evening", "items": ["dress_011"]}
    ]

Items that are missing, failed validation or have a garment type the app cannot wear yet are
skipped with a warning, so one bad item never stops the mirror. Only metadata.json is read here
(cheap); the GLB is loaded when the outfit is shown (lazy, outside the per-frame path).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from tryon.garments.halo_loader import SUPPORTED_CATEGORIES, read_item_status
from tryon.reconstruct.pipeline import ReconstructionError, category_from_name
from tryon.reconstruct.report import hidden_reason

log = logging.getLogger(__name__)

OUTFITS_FILENAME = "outfits.json"
# body slots each category covers; one garment per slot is worn (a dress covers top and bottom)
_SLOTS = {
    "tshirt": ("top",),
    "sweatshirt": ("top",),
    "jacket": ("outer",),  # over a T-shirt in outfits.json; on its own a top in the auto rules
    "jeans": ("bottom",),
    "dress": ("top", "bottom"),
}


@dataclass(frozen=True)
class HaloOutfit:
    name: str
    items: tuple[Path, ...]


@dataclass(frozen=True)
class HaloWardrobe:
    """Wearable items found in the wardrobe folder, sorted into what the rules need."""

    tops: tuple[Path, ...] = ()  # worn on the current bottom
    bottoms: tuple[Path, ...] = ()
    dresses: tuple[Path, ...] = ()  # worn alone
    file_outfits: tuple[HaloOutfit, ...] | None = None  # outfits.json, overrides the rules

    @property
    def item_names(self) -> set[str]:
        names = {p.name for p in (*self.tops, *self.bottoms, *self.dresses)}
        for o in self.file_outfits or ():
            names.update(p.name for p in o.items)
        return names

    def outfits(self, bottom_idx: int = 0) -> list[HaloOutfit]:
        """Outfits in G order; bottom_idx picks the bottom worn under the tops (key 2)."""
        if self.file_outfits is not None:
            return list(self.file_outfits)
        bottom = self.bottoms[bottom_idx % len(self.bottoms)] if self.bottoms else None
        out = [
            HaloOutfit(f"{t.name} + {bottom.name}", (t, bottom)) if bottom else HaloOutfit(t.name, (t,))
            for t in self.tops
        ]
        out += [HaloOutfit(d.name, (d,)) for d in self.dresses]
        if not out and bottom is not None:
            out = [HaloOutfit(bottom.name, (bottom,))]
        return out


def usable_item(item_dir: Path) -> tuple[str | None, str]:
    """(category, "") when the item can be worn, else (None, reason)."""
    if not (item_dir / "garment.glb").is_file():
        try:
            category_from_name(item_dir.name)  # dress_*, jacket_*: cannot be built at all yet
        except ReconstructionError as exc:
            return None, str(exc)
        return None, "not built yet (run: python -m tryon.reconstruct --all)"
    hidden = hidden_reason(item_dir)
    if hidden is not None:
        return None, hidden
    meta = read_item_status(item_dir)
    category = meta.get("category")
    if category not in SUPPORTED_CATEGORIES or category not in _SLOTS:
        return None, f"garment type {category!r} is not supported yet"
    if meta.get("status") != "valid":
        return None, f"status is {meta.get('status')!r} (see {item_dir / 'metadata.json'})"
    return str(category), ""


def _usable_items(names: list[str], wardrobe_dir: Path, outfit: str) -> tuple[Path, ...]:
    kept: dict[str, Path] = {}  # item name -> folder, in order
    owner: dict[str, str] = {}  # slot -> item name wearing it
    for name in names:
        item_dir = wardrobe_dir / name
        category, reason = usable_item(item_dir)
        if category is None:
            log.warning("Outfit %r: skipping %s: %s", outfit, name, reason)
            continue
        for slot in _SLOTS[category]:
            old = owner.get(slot)
            if old is not None and old in kept:
                log.warning(
                    "Outfit %r: %s and %s both cover the %s; wearing %s", outfit, old, name, slot, name
                )
                del kept[old]
            owner[slot] = name
        kept[name] = item_dir
    return tuple(kept.values())


def scan_halo_wardrobe(wardrobe_dir: Path, outfits_file: Path | None = None) -> HaloWardrobe:
    """Wearable items of wardrobe_dir plus outfits_file (default <wardrobe_dir>/outfits.json).

    Raises ValueError when an outfits file exists but is not a list of {"name", "items"} objects,
    or when a named outfits_file does not exist."""
    wardrobe_dir = Path(wardrobe_dir)
    path = Path(outfits_file) if outfits_file is not None else wardrobe_dir / OUTFITS_FILENAME
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: not valid JSON ({exc})") from exc
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a list of outfits")
        outfits: list[HaloOutfit] = []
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
        return HaloWardrobe(file_outfits=tuple(outfits))
    if outfits_file is not None:
        raise ValueError(f"outfits file not found: {path}")

    tops: list[Path] = []
    bottoms: list[Path] = []
    dresses: list[Path] = []
    for item_dir in sorted(p for p in wardrobe_dir.iterdir() if p.is_dir()) if wardrobe_dir.is_dir() else []:
        category, reason = usable_item(item_dir)
        if category is None:
            log.warning("Wardrobe: skipping %s: %s", item_dir.name, reason)
        elif category == "dress":
            dresses.append(item_dir)
        elif "bottom" in _SLOTS[category]:
            bottoms.append(item_dir)
        else:
            tops.append(item_dir)
    return HaloWardrobe(tuple(tops), tuple(bottoms), tuple(dresses))


def load_halo_outfits(wardrobe_dir: Path, outfits_file: Path | None = None) -> list[HaloOutfit]:
    """Outfits in G order (outfits file, or the automatic rules with the first bottom)."""
    return scan_halo_wardrobe(wardrobe_dir, outfits_file).outfits()
