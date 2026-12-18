"""The mirror's interface: which screen is up, what a press does, and the picture to lay over the video.

It owns no camera and no renderer. The app tells it what is going on once per frame and reads back
the clothes to show, the settings, and an overlay.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tryon.body import BodyState
from tryon.garments.halo_loader import read_item_status
from tryon.ui.cursor import Dwell, HandCursor
from tryon.ui.debug import Check
from tryon.ui.draw import Painter, draw_live
from tryon.ui.screens import Item, Model, Widget, build, hit, pages_for

log = logging.getLogger(__name__)

MAX_SIDE = 1280  # the interface is drawn at most this large and scaled up by the GPU
PREVIEW_AFTER_S = 0.25  # pointing at a garment this long puts it on as a preview
MENU_TIMEOUT_S = 15.0  # a menu nobody points at closes by itself
CAMERA_LOST_S = 2.5
_MENUS = ("wardrobe", "outfit", "saved", "new")
_LABELS = {
    "tshirt": "T-shirt",
    "sweatshirt": "Sweatshirt",
    "jacket": "Jacket",
    "jeans": "Pants",
    "dress": "Dress",
}

CAMERA_VIEWS = ("Normal", "Skeleton", "Depth")
SHAPES = ("Auto", "Wide", "Tall")
HOLD_TIMES = (0.7, 1.0, 1.5)


@dataclass(frozen=True)
class Tick:
    """What the app knows this frame."""

    now_s: float
    size: tuple[int, int]  # window framebuffer, pixels
    state: BodyState | None
    nobody: bool
    dressed: bool
    positioning: bool
    measuring: bool
    message: tuple[str, str]
    progress: float
    frame_age_s: float
    mouse: tuple[float, float, bool] | None  # fractions of the window, and whether it was clicked
    worn: tuple[Path, ...]
    info: tuple[tuple[str, str], ...]
    toast: str = ""
    checks: tuple[Check, ...] = ()


class StudioUI:
    def __init__(self, saved_path: Path) -> None:
        self.camera_view = CAMERA_VIEWS[0]
        self.shape = SHAPES[0]
        self.preview: tuple[Path, ...] | None = None  # clothes to show instead of the worn ones
        self._saved_path = saved_path
        self._saved: list[list[str]] = _read_saved(saved_path)
        self._items: dict[str, tuple[Path, str, Item]] = {}  # folder name -> (folder, category, item)
        self._painter = Painter()
        self._hand = HandCursor()
        self._dwell = Dwell(HOLD_TIMES[1])
        self._open = ""  # menu opened by the person; "" = whatever the situation calls for
        self._demo_error = False
        self._tab = "Tops"
        self._dbg_sel = ""
        self._page = 0
        self._editing = False
        self._new: list[str] = []
        self._toast = ""
        self._toast_until = 0.0
        self._last_used = 0.0
        self._hover_since = 0.0
        self._hover: str | None = None
        self._screen = ""
        self._key: Any = None
        self._widgets: list[Widget] = []
        self._static: np.ndarray | None = None
        self._layer: np.ndarray | None = None
        self._last_live: Any = None
        self.screen = "welcome"

    def set_catalog(self, folders: list[Path]) -> None:
        """The wearable garments. Reads names and thumbnails, so call it on changes, not per frame."""
        items: dict[str, tuple[Path, str, Item]] = {}
        counts: dict[str, int] = {}
        for folder in sorted(set(folders), key=lambda p: p.name):
            category = str(read_item_status(folder).get("category") or "")
            label = _LABELS.get(category, "Garment")
            counts[label] = counts.get(label, 0) + 1
            image = folder / "texture_front.png"
            if not image.is_file():
                image = folder / "preview.png"
            items[folder.name] = (
                folder,
                category,
                Item(folder.name, f"{label} {counts[label]}", (str(image),)),
            )
        self._painter.preload([i.images[0] for _, _, i in items.values()])
        self._items = items
        self._key = None

    def announce(self, names: list[str]) -> None:
        self._new = [n for n in names if n in self._items]

    def show_toast(self, text: str, now_s: float, seconds: float = 3.0) -> None:
        self._toast, self._toast_until = text, now_s + seconds

    def _slot(self, category: str) -> str:
        return "Pants" if category == "jeans" else "Tops"

    def _wear(self, key: str, worn: tuple[Path, ...]) -> tuple[Path, ...]:
        folder, category, _ = self._items[key]
        if category == "dress":
            return (folder,)
        slot = self._slot(category)
        kept = []
        for p in worn:
            other = self._items.get(p.name)
            if other is not None and other[1] != "dress" and self._slot(other[1]) != slot:
                kept.append(p)
        return (folder, *kept)

    def _decide_screen(self, t: Tick) -> str:
        if self._open in ("settings", "debug"):
            return self._open
        if self._demo_error or t.frame_age_s > CAMERA_LOST_S:
            return "error"
        if t.nobody:
            self._open = ""
            return "welcome"
        if t.measuring:
            return "measure"
        if not t.dressed:
            return "position" if t.positioning else "measure"
        if self._open:
            return self._open
        return "new" if self._new else "mirror"

    def _model(self, t: Tick, screen: str) -> Model:
        worn = {p.name for p in t.worn}
        items: tuple[Item, ...] = ()
        tabs = ("Tops", "Pants")
        wearing: tuple[tuple[str, Item | None], ...] = ()
        if screen == "wardrobe":
            items = tuple(
                Item(k, it.name, it.images, k in worn)
                for k, (_, cat, it) in self._items.items()
                if self._slot(cat) == self._tab
            )
        elif screen == "saved":
            items = tuple(
                Item(
                    str(i),
                    f"Outfit {i + 1}",
                    tuple(self._items[n][2].images[0] for n in names if n in self._items),
                    set(names) == worn,
                )
                for i, names in enumerate(self._saved)
            )
        elif screen == "new":
            items = (self._items[self._new[0]][2],)
        elif screen == "outfit":
            slots: dict[str, Item | None] = {"Tops": None, "Pants": None}
            for p in t.worn:
                if p.name in self._items:
                    _, cat, it = self._items[p.name]
                    slots[self._slot(cat)] = it
            wearing = tuple(slots.items())
        info: tuple[tuple[str, str], ...] = ()
        options: tuple[tuple[str, str, str], ...] = ()
        if screen == "settings":
            info = t.info
            options = (
                ("open:debug", "Debug: where is the problem?", ""),
                ("opt:view", "Camera view", self.camera_view),
                ("opt:shape", "Screen shape", self.shape),
                ("opt:hold", "Hold to press", f"{self._dwell.hold_s:g} s"),
                ("opt:measure", "Measure me again", ""),
                ("opt:new", "Show the new clothes screen", ""),
                ("opt:error", "Show the camera problem screen", ""),
            )
        return Model(
            screen=screen,
            message=t.message if screen != "mirror" or t.message[0] else ("", ""),
            progress=round(t.progress, 2) if screen == "measure" else 0.0,
            tabs=tabs,
            tab=self._tab,
            items=items,
            page=self._page,
            wearing=wearing,
            editing=self._editing and screen == "saved",
            info=info,
            options=options,
            checks=t.checks if screen == "debug" else (),
            debug_sel=self._dbg_sel,
            toast=t.toast or (self._toast if t.now_s < self._toast_until else ""),
        )

    def update(self, t: Tick) -> tuple[tuple[str, Any] | None, np.ndarray, bool]:
        """(command for the app or None, overlay picture, whether the picture changed).

        Commands: ("wear", folders), ("measure", None)."""
        screen = self._decide_screen(t)
        if screen != self._screen:
            self._editing = False
        w, h = t.size
        scale = min(MAX_SIDE / max(w, h, 1), 1.0)
        w, h = max(round(w * scale), 2), max(round(h * scale), 2)

        model = self._model(t, screen)
        key = (model, w, h)
        rebuilt = key != self._key or self._static is None
        if rebuilt:
            self._key = key
            self._widgets = build(model, w, h)
            self._static = self._painter.paint(self._widgets, w, h)

        pointer = None
        clicked = False
        if t.mouse is not None:
            pointer = (t.mouse[0] * w, t.mouse[1] * h)
            clicked = t.mouse[2]
        elif screen not in ("measure", "position"):  # arms move freely while being measured
            hand = self._hand.update(t.state)
            if hand is not None:
                pointer = (hand[0] * w, hand[1] * h)
        target = hit(self._widgets, *pointer) if pointer else None
        if pointer is not None:
            self._last_used = t.now_s
        if screen != self._screen:
            self._screen = screen
            self._last_used = t.now_s
            self._dwell.lock(target, t.now_s)
        fired = self._dwell.update(target, t.now_s)
        if clicked and target:
            fired = target
            self._dwell.lock(target, t.now_s)
        if self._open in _MENUS and t.now_s - self._last_used > MENU_TIMEOUT_S:
            self._open = ""
        self.screen = screen
        self._update_preview(screen, target, t)
        command = self._press(fired, t) if fired else None
        if fired:
            self._dwell.lock(target, t.now_s)

        live = (target, round(self._dwell.progress, 2), pointer and (int(pointer[0]), int(pointer[1])))
        changed = rebuilt or live != self._last_live
        if changed or self._layer is None:
            self._last_live = live
            if self._layer is None or self._layer.shape != self._static.shape:
                self._layer = np.empty_like(self._static)
            np.copyto(self._layer, self._static)
            draw_live(self._layer, self._widgets, target, self._dwell.progress, live[2])
        return command, self._layer, changed

    def _update_preview(self, screen: str, target: str | None, t: Tick) -> None:
        if target != self._hover:
            self._hover, self._hover_since = target, t.now_s
        self.preview = None
        if screen != "wardrobe" or not target or not target.startswith("item:"):
            return
        key = target[5:]
        if key in self._items and t.now_s - self._hover_since >= PREVIEW_AFTER_S:
            self.preview = self._wear(key, t.worn)

    def _press(self, action: str, t: Tick) -> tuple[str, Any] | None:
        now = t.now_s
        kind, _, arg = action.partition(":")
        if kind == "open":
            self._open, self._page, self._demo_error = arg, 0, False
            if arg == "wardrobe":
                self._open_tab("Tops", t.worn)
        elif kind == "close":
            self._open = ""
        elif kind == "dbg":
            self._dbg_sel = arg
        elif kind == "save_report":
            return ("report", None)
        elif kind == "tab":
            self._open_tab(arg, t.worn)
        elif kind == "change":
            self._open = "wardrobe"
            self._open_tab(arg, t.worn)
        elif kind in ("next", "prev"):
            if self._screen == "saved":
                count = len(self._saved)
            else:
                count = sum(self._slot(c) == self._tab for _, c, _ in self._items.values())
            self._page = (self._page + (1 if kind == "next" else -1)) % pages_for(count)
        elif kind == "edit":
            self._editing = not self._editing
        elif kind == "save":
            names = sorted(p.name for p in t.worn if p.name in self._items)
            if not names:
                self.show_toast("Nothing to save yet", now)
            elif any(sorted(s) == names for s in self._saved):
                self.show_toast("This outfit is already saved", now)
            else:
                self._saved.append(names)
                self._write_saved()
                self.show_toast("Outfit saved", now)
        elif kind == "later":
            self._new = []
        elif kind == "try":
            key, self._new = self._new[0], []
            if key in self._items:
                return ("wear", self._wear(key, t.worn))
        elif kind == "item" and self._screen == "wardrobe":
            self._open = ""
            self.show_toast(f"{self._items[arg][2].name} is on", now)
            return ("wear", self._wear(arg, t.worn))
        elif kind == "item" and self._screen == "saved":
            idx = int(arg)
            if self._editing:
                del self._saved[idx]
                self._write_saved()
                self._page = min(self._page, pages_for(len(self._saved)) - 1)
            else:
                folders = tuple(self._items[n][0] for n in self._saved[idx] if n in self._items)
                if folders:
                    self._open = ""
                    return ("wear", folders)
                self.show_toast("These clothes are not on the mirror any more", now)
        elif kind == "opt":
            return self._option(arg, now)
        return None

    def _option(self, name: str, now_s: float) -> tuple[str, Any] | None:
        if name == "view":
            self.camera_view = _after(CAMERA_VIEWS, self.camera_view)
        elif name == "shape":
            self.shape = _after(SHAPES, self.shape)
        elif name == "hold":
            self._dwell.hold_s = _after(HOLD_TIMES, self._dwell.hold_s)
        elif name == "measure":
            self._open = ""
            return ("measure", None)
        elif name == "new":
            if self._items:
                self._open, self._new = "", [next(iter(self._items))]
            else:
                self.show_toast("Add a garment first", now_s)
        elif name == "error":
            self._open, self._demo_error = "", True
        return None

    def _open_tab(self, tab: str, worn: tuple[Path, ...]) -> None:
        self._tab, self._page = tab, 0
        keys = [k for k, (_, c, _) in self._items.items() if self._slot(c) == tab]
        for p in worn:
            if p.name in keys:  # start on the page with the garment being worn
                self._page = keys.index(p.name) // 4

    def _write_saved(self) -> None:
        data = json.dumps(self._saved, indent=1)

        def write() -> None:
            try:
                self._saved_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self._saved_path.with_suffix(".tmp")
                tmp.write_text(data, encoding="utf-8")
                tmp.replace(self._saved_path)
            except OSError as exc:
                log.warning("Saved outfits not written: %s", exc)

        threading.Thread(target=write, name="save-outfits", daemon=True).start()


def _after(values: tuple, current: Any) -> Any:
    return values[(values.index(current) + 1) % len(values)]


def _read_saved(path: Path) -> list[list[str]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [e for e in data if isinstance(e, list) and e and all(isinstance(n, str) for n in e)]


def depth_picture(depth_mm: np.ndarray | None, size: tuple[int, int]) -> np.ndarray:
    """The depth sensor's picture in color (near = warm), for the settings' camera view."""
    w, h = size
    if depth_mm is None:
        out = np.zeros((h, w, 3), np.uint8)
        cv2.putText(
            out, "No depth sensor", (w // 6, h // 2), cv2.FONT_HERSHEY_SIMPLEX, w / 500, (200, 200, 200), 2
        )
        return out
    near = np.clip((4500.0 - depth_mm.astype(np.float32)) / 4000.0 * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(near, cv2.COLORMAP_TURBO)
    color[depth_mm == 0] = 0
    return cv2.resize(color, size, interpolation=cv2.INTER_NEAREST)
