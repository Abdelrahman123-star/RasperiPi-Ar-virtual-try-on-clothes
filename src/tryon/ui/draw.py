"""Draws the screens in the Studio style: dark rounded panels, soft pink accent.

The static picture is drawn with Pillow only when a screen changes. Each frame only adds the hold bar
and the hand pointer with OpenCV. Output is premultiplied BGRA, as the renderer's overlay expects.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tryon.ui.screens import Widget

log = logging.getLogger(__name__)

PANEL = (29, 29, 34, 225)
BUTTON = (41, 41, 47, 235)
BORDER = (66, 66, 76, 255)
ACCENT = (232, 180, 176, 255)
ON_ACCENT = (59, 23, 20, 255)
TEXT = (245, 242, 239, 255)
MUTED = (172, 169, 176, 255)
LEVEL = {"ok": (110, 200, 130, 255), "warn": (240, 190, 80, 255), "bad": (235, 90, 90, 255)}

_TEXT_STYLES = {  # style: (size as a share of the box height, color, horizontal align)
    "brand": (0.95, TEXT, "center"),
    "title": (0.66, TEXT, "center"),
    "body": (0.74, MUTED, "center"),
    "muted": (0.72, MUTED, "center"),
    "key": (0.62, MUTED, "left"),
    "value": (0.62, TEXT, "right"),
}


class Painter:
    def __init__(self) -> None:
        self._fonts: dict[int, ImageFont.FreeTypeFont] = {}
        self._thumbs: dict[str, Image.Image | None] = {}

    def preload(self, paths: list[str]) -> None:
        """Read thumbnails now, so drawing a screen never waits for the disk."""
        for path in paths:
            if path in self._thumbs:
                continue
            try:
                with Image.open(Path(path)) as im:
                    thumb = im.convert("RGBA")
                box = thumb.getbbox(alpha_only=True)
                if box:
                    thumb = thumb.crop(box)
                thumb.thumbnail((420, 420))
                self._thumbs[path] = thumb
            except OSError as exc:
                log.warning("No thumbnail for %s: %s", path, exc)
                self._thumbs[path] = None

    def _font(self, size: int) -> ImageFont.FreeTypeFont:
        size = max(size, 8)
        if size not in self._fonts:
            self._fonts[size] = ImageFont.load_default(size=size)
        return self._fonts[size]

    def _text(
        self,
        d: ImageDraw.ImageDraw,
        rect: tuple[int, int, int, int],
        text: str,
        size: float,
        color: tuple[int, ...],
        align: str = "center",
    ) -> None:
        if not text:
            return
        x, y, w, h = rect
        font = self._font(int(size))
        length = d.textlength(text, font=font)
        if length > w > 0:
            font = self._font(int(size * w / length))
            if font.size < 0.62 * size:  # too long even when small: cut it
                font = self._font(int(0.62 * size))
                while text and d.textlength(text + "...", font=font) > w:
                    text = text[:-1]
                text += "..."
        ax, anchor = {"center": (x + w / 2, "mm"), "left": (x, "lm"), "right": (x + w, "rm")}[align]
        d.text((ax, y + h / 2), text, font=font, fill=color, anchor=anchor)

    def _images(self, canvas: Image.Image, rect: tuple[int, int, int, int], paths: tuple[str, ...]) -> None:
        x, y, w, h = rect
        thumbs = [t for p in paths if (t := self._thumbs.get(p)) is not None]
        if not thumbs or w < 4 or h < 4:
            return
        each = h // len(thumbs)
        for i, thumb in enumerate(thumbs):
            scale = min(w / thumb.width, each / thumb.height)
            size = (max(int(thumb.width * scale), 1), max(int(thumb.height * scale), 1))
            fitted = thumb.resize(size, Image.Resampling.BILINEAR)
            canvas.alpha_composite(fitted, (x + (w - size[0]) // 2, y + i * each + (each - size[1]) // 2))

    def paint(self, widgets: list[Widget], w: int, h: int) -> np.ndarray:
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)
        for wd in widgets:
            x, y, rw, rh = wd.rect
            box = (x, y, x + rw, y + rh)
            radius = min(rw, rh) // 3
            if wd.kind == "shade":
                d.rectangle(box, fill=(10, 10, 12, 215))
            elif wd.kind == "panel":
                d.rounded_rectangle(box, radius=min(radius, 26), fill=PANEL)
            elif wd.kind == "button":
                accent = wd.style == "accent"
                d.rounded_rectangle(
                    box,
                    radius=radius,
                    fill=ACCENT if accent else BUTTON,
                    outline=ACCENT if accent else BORDER,
                )
                inner = (x + rh // 4, y, rw - rh // 2, rh)
                self._text(d, inner, wd.text, rh * 0.42, ON_ACCENT if accent else TEXT)
            elif wd.kind == "card":
                worn = wd.style == "accent"
                d.rounded_rectangle(
                    box,
                    radius=min(radius, 20),
                    fill=BUTTON,
                    outline=ACCENT if worn else BORDER,
                    width=3 if worn else 1,
                )
                label_h = max(rh // 6, 18)
                m = rw // 12
                self._images(canvas, (x + m, y + m, rw - 2 * m, rh - label_h - m - 10), wd.images)
                self._text(
                    d,
                    (x + 8, y + rh - label_h - 10, rw - 16, label_h),
                    wd.text,
                    min(label_h * 0.7, rw / 8),
                    TEXT,
                )
            elif wd.kind == "inner":
                d.rounded_rectangle(box, radius=min(radius, 20), fill=BUTTON, outline=BORDER)
            elif wd.kind == "row":
                color = LEVEL.get(wd.style, MUTED)
                picked = wd.value > 0
                d.rounded_rectangle(
                    box,
                    radius=min(radius, 16),
                    fill=BUTTON,
                    outline=color if picked or not wd.action else BORDER,
                    width=3 if picked or not wd.action else 1,
                )
                r = max(rh // 7, 5)
                d.ellipse((x + rh // 3 - r, y + rh // 2 - r, x + rh // 3 + r, y + rh // 2 + r), fill=color)
                tx = x + rh * 2 // 3 + r
                width = rw - (tx - x) - 10
                if wd.detail:
                    self._text(d, (tx, y + rh * 0.08, width, rh * 0.42), wd.text, rh * 0.32, TEXT, "left")
                    self._text(d, (tx, y + rh * 0.50, width, rh * 0.40), wd.detail, rh * 0.26, MUTED, "left")
                else:  # no room for a second line
                    self._text(d, (tx, y, width, rh), wd.text, rh * 0.5, TEXT, "left")
            elif wd.kind == "image":
                self._images(canvas, wd.rect, wd.images)
            elif wd.kind == "bar":
                d.rounded_rectangle(box, radius=rh // 2, fill=BORDER)
            elif wd.kind == "toast":
                d.rounded_rectangle(box, radius=rh // 2, fill=ACCENT)
                self._text(d, (x + rh // 2, y, rw - rh, rh), wd.text, rh * 0.46, ON_ACCENT)
            elif wd.kind == "text":
                share, color, align = _TEXT_STYLES[wd.style]
                self._text(d, wd.rect, wd.text, rh * share, color, align)
        rgba = np.asarray(canvas)
        out = np.empty_like(rgba)
        alpha = rgba[..., 3:4].astype(np.uint16)
        out[..., :3] = (rgba[..., 2::-1].astype(np.uint16) * alpha + 127) // 255
        out[..., 3] = rgba[..., 3]
        return out


def draw_live(
    layer: np.ndarray,
    widgets: list[Widget],
    target: str | None,
    hold: float,
    pointer: tuple[int, int] | None,
) -> None:
    """The parts that move every frame, drawn in place on a copy of the static picture."""
    accent = (ACCENT[2], ACCENT[1], ACCENT[0], 255)
    for wd in widgets:
        x, y, w, h = wd.rect
        if wd.kind == "bar" and wd.value > 0:
            fill = int(w * min(wd.value, 1.0))
            if fill > 2:
                cv2.rectangle(layer, (x, y), (x + fill, y + h - 1), accent, -1)
        elif wd.action and wd.action == target:
            cv2.rectangle(layer, (x + 2, y + 2), (x + w - 3, y + h - 3), accent, 2, cv2.LINE_AA)
            if hold > 0:
                dark = (ON_ACCENT[2], ON_ACCENT[1], ON_ACCENT[0], 255)
                color = dark if wd.style == "accent" and wd.kind == "button" else accent
                m, bar_h = max(h // 5, 12), max(h // 14, 5)
                x1 = x + m + int((w - 2 * m) * hold)
                cv2.rectangle(layer, (x + m, y + h - bar_h - 6), (x1, y + h - 6), color, -1)
    if pointer is not None:
        r = max(min(layer.shape[:2]) // 40, 10)
        cv2.circle(layer, pointer, r, (90, 90, 90, 90), -1, cv2.LINE_AA)
        cv2.circle(layer, pointer, r, (255, 255, 255, 255), 2, cv2.LINE_AA)
        if target and hold > 0:
            cv2.ellipse(layer, pointer, (r + 6, r + 6), -90, 0, 360 * hold, accent, 4, cv2.LINE_AA)
