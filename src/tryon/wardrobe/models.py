"""Wardrobe item data model and Supabase row / JSON cache serialization (Phase 6).

Matches the real phone-app schema documented in docs/SCHEMA_NOTES.md:
`public.wardrobe_items` with `id, name, category, crop_base64, colors, attributes, updated_at`.
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class WardrobeItem:
    """Normalized wardrobe garment item stored in local cache and used by the mirror UI."""

    id: str
    name: str
    category: str
    subtype: str | None = None
    pattern: str | None = None
    dominant_color: tuple[float, float, float] = (0.20, 0.34, 0.56)
    secondary_color: tuple[float, float, float] = (0.92, 0.92, 0.90)
    image_path: Path | None = None
    updated_at: str = ""

    def to_cache_dict(self, cache_dir: Path) -> dict[str, Any]:
        rel_img: str | None = None
        if self.image_path is not None:
            try:
                rel_img = str(self.image_path.relative_to(cache_dir)).replace("\\", "/")
            except ValueError:
                rel_img = str(self.image_path)
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "subtype": self.subtype,
            "pattern": self.pattern,
            "dominant_color": [round(float(c), 4) for c in self.dominant_color],
            "secondary_color": [round(float(c), 4) for c in self.secondary_color],
            "image_path": rel_img,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_cache_dict(cls, data: dict[str, Any], cache_dir: Path) -> WardrobeItem:
        img_raw = data.get("image_path")
        img_path: Path | None = None
        if img_raw:
            p = Path(str(img_raw))
            img_path = p if p.is_absolute() else (cache_dir / p)
        dom = _parse_rgb01(data.get("dominant_color"), (0.20, 0.34, 0.56))
        sec = _parse_rgb01(data.get("secondary_color"), (0.92, 0.92, 0.90))
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "Garment")),
            category=str(data.get("category", "tshirt")),
            subtype=str(data["subtype"]) if data.get("subtype") else None,
            pattern=str(data["pattern"]) if data.get("pattern") else None,
            dominant_color=dom,
            secondary_color=sec,
            image_path=img_path,
            updated_at=str(data.get("updated_at", "")),
        )


def _parse_rgb01(raw: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        vals = [float(raw[i]) for i in range(3)]
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        return (
            float(min(max(vals[0], 0.0), 1.0)),
            float(min(max(vals[1], 0.0), 1.0)),
            float(min(max(vals[2], 0.0), 1.0)),
        )
    return default


def _parse_hex_rgb01(hex_str: str) -> tuple[float, float, float] | None:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
    except ValueError:
        return None


def _extract_colors_from_jsonb(
    colors_raw: Any,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    default_dom = (0.20, 0.34, 0.56)
    default_sec = (0.92, 0.92, 0.90)
    if not isinstance(colors_raw, list) or not colors_raw:
        return default_dom, default_sec

    parsed: list[tuple[float, float, float]] = []
    for entry in colors_raw:
        if not isinstance(entry, dict):
            continue
        if "rgb" in entry and isinstance(entry["rgb"], (list, tuple)) and len(entry["rgb"]) >= 3:
            parsed.append(_parse_rgb01(entry["rgb"], default_dom))
        elif "hex" in entry and isinstance(entry["hex"], str):
            c = _parse_hex_rgb01(entry["hex"])
            if c is not None:
                parsed.append(c)

    if not parsed:
        return default_dom, default_sec
    dom = parsed[0]
    sec = parsed[1] if len(parsed) > 1 else default_sec
    return dom, sec


def _extract_attr_predicted(attrs: Any, key: str) -> str | None:
    if not isinstance(attrs, dict):
        return None
    group = attrs.get(key)
    if isinstance(group, dict):
        pred = group.get("predicted")
        return str(pred) if pred else None
    if isinstance(group, str) and group:
        return group
    return None


def decode_crop_base64(crop_b64: str | None, out_path: Path, force_write: bool = False) -> Path | None:
    """Decode a base64 data URI (`data:image/jpeg;base64,...`) to `out_path` once."""
    if not crop_b64 or not isinstance(crop_b64, str):
        return None
    if out_path.exists() and not force_write:
        return out_path
    payload = crop_b64.split(",", 1)[1] if "," in crop_b64 else crop_b64
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception as exc:
        log.warning("Failed to decode crop_base64 for %s: %s", out_path.name, exc)
        return None
    if len(raw) < 32:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(out_path)
    return out_path


def parse_supabase_row(
    row: dict[str, Any],
    images_dir: Path,
    existing_updated_at: str | None = None,
) -> WardrobeItem:
    """Convert one `public.wardrobe_items` row into a `WardrobeItem` and cache its cutout image."""
    item_id = str(row.get("id", ""))
    safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in item_id) or "item"
    updated_at = str(row.get("updated_at", ""))
    crop_b64 = row.get("crop_base64")
    ext = ".png" if isinstance(crop_b64, str) and "image/png" in crop_b64[:40] else ".jpg"
    img_target = images_dir / f"{safe_id}{ext}"
    force_write = existing_updated_at is not None and existing_updated_at != updated_at
    image_path = decode_crop_base64(crop_b64, img_target, force_write=force_write)

    dom, sec = _extract_colors_from_jsonb(row.get("colors"))
    attrs = row.get("attributes")
    return WardrobeItem(
        id=item_id,
        name=str(row.get("name") or "Garment"),
        category=str(row.get("category") or "tshirt"),
        subtype=_extract_attr_predicted(attrs, "subtype"),
        pattern=_extract_attr_predicted(attrs, "pattern"),
        dominant_color=dom,
        secondary_color=sec,
        image_path=image_path,
        updated_at=updated_at,
    )

