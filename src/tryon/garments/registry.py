"""Category & pattern registry mapping phone-app wardrobe items to 3D garments (Phase 6).

Category and pattern names match the real phone-app schema in docs/SCHEMA_NOTES.md
(Roboflow `deepfashion2-m-10k/2` + Fashion-CLIP `SUBTYPE_TAXONOMY` / `PATTERN_CANDIDATES`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from tryon.garments.textures import TextureSpec
from tryon.wardrobe.models import WardrobeItem

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GarmentMapping:
    """Resolved outfit slot (`bottom` | `top` | `outer`) and garment config name."""

    slot: str
    garment_type: str
    fit_category: str = "top"


def resolve_garment_mapping(category: str, subtype: str | None = None) -> GarmentMapping:
    """Map a phone-app `category` (+ optional Fashion-CLIP `subtype`) to `(slot, garment_type)`."""
    cat = (category or "").strip().lower().replace("-", "_").replace(" ", "_")
    sub = (subtype or "").strip().lower()

    # Outer layers (layer 3)
    if any(k in cat for k in ("outwear", "outer", "jacket", "coat", "blazer", "cardigan")):
        return GarmentMapping(
            slot="outer", garment_type="jacket", fit_category="coat" if "coat" in f"{cat} {sub}" else "jacket"
        )
    if any(k in sub for k in ("jacket", "coat", "blazer", "cardigan", "windbreaker")):
        return GarmentMapping(slot="outer", garment_type="jacket", fit_category="jacket")

    # Bottom layers (layer 0) — check "shorts" carefully so "short_sleeved_shirt" does not match!
    if cat == "shorts" or "short" in sub.split() or "shorts" in cat.split("_") or "shorts" in sub:
        return GarmentMapping(slot="bottom", garment_type="shorts", fit_category="shorts")
    if any(k in cat for k in ("trouser", "pant", "jean", "skirt", "bottom", "chino", "jogger")):
        return GarmentMapping(
            slot="bottom", garment_type="pants", fit_category="skirt" if "skirt" in cat else "trousers"
        )
    if any(k in sub for k in ("jean", "trouser", "pant", "chino", "jogger", "sweatpant")):
        return GarmentMapping(slot="bottom", garment_type="pants", fit_category="trousers")

    # Dresses first: "long_sleeved_dress" must not be caught by the long-sleeve rule below.
    if "dress" in cat:
        return GarmentMapping(slot="top", garment_type="tshirt", fit_category="dress")

    # Long-sleeve tops (layer 1)
    if "long_sleeved" in cat or any(k in cat for k in ("longsleeve", "sweater", "hoodie", "sweatshirt")):
        return GarmentMapping(
            slot="top", garment_type="longsleeve", fit_category="hoodie" if "hoodie" in cat else "longsleeve"
        )
    if any(k in sub for k in ("sweater", "hoodie", "sweatshirt", "button-up", "long")):
        return GarmentMapping(
            slot="top", garment_type="longsleeve", fit_category="shirt" if "button" in sub else "longsleeve"
        )

    # Short-sleeve tops (layer 1)
    if any(k in cat for k in ("shirt", "tee", "top", "vest", "sling", "polo")):
        if "dress" in sub:
            return GarmentMapping(slot="top", garment_type="tshirt", fit_category="dress")
        return GarmentMapping(slot="top", garment_type="tshirt", fit_category="tshirt")

    log.warning("Unknown wardrobe category %r (subtype=%r); falling back to top/tshirt", category, subtype)
    return GarmentMapping(slot="top", garment_type="tshirt", fit_category="top")


def map_pattern_label(pattern: str | None) -> str:
    """Map Fashion-CLIP `PATTERN_CANDIDATES` string to Phase 5 texture pattern name."""
    p = (pattern or "").strip().lower()
    if not p or "solid" in p or "plain" in p:
        return "solid"
    if "stripe" in p:
        return "striped"
    if "plaid" in p or "tartan" in p or "check" in p or "gingham" in p:
        return "checked"
    if any(k in p for k in ("print", "graphic", "logo", "floral", "camo", "polka", "dot")):
        return "printed"
    return "solid"


def texture_spec_from_item(item: WardrobeItem) -> TextureSpec:
    """Build a Phase 5 `TextureSpec` for a `WardrobeItem` (using cached cutout if present)."""
    pattern = map_pattern_label(item.pattern)
    cutout = item.image_path if (item.image_path is not None and item.image_path.exists()) else None
    return TextureSpec(
        name=f"wb_{item.id or item.name}",
        pattern=pattern,
        primary_color=item.dominant_color,
        secondary_color=item.secondary_color,
        cutout_path=cutout,
        tile_repeat=(4, 4),
        size=512,
    )
